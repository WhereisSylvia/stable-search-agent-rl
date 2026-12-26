import numpy as np
import torch
from collections import defaultdict
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .tensor_helper import TensorHelper, TensorConfig
from verl import DataProto
from verl.utils.reward_score.qa_em import SEARCH_ANSWER_ACTION
from verl.utils.tracking import Tracking
import shutil
import requests

@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int 
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    no_think_rl: bool=False
    search_url: str = None
    topk: int = 3

class LLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length
        ))

    def _batch_tokenize(self, responses: List[str], *, with_offsets: bool = False):
        """Tokenize a batch of responses."""
        options = {'return_offsets_mapping': True} if with_offsets else {}
        encoded = self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest",
            **options,
        )
        return (encoded['input_ids'], encoded['offset_mapping']) if with_offsets else encoded['input_ids']

    def _postprocess_responses(self, responses: torch.Tensor, *, with_offsets: bool = False):
        """Process responses to stop at search operation or answer operation."""
        responses_str = self.tokenizer.batch_decode(
            responses, 
            skip_special_tokens=True
        )

        responses_str = [resp[:action.end()] if (action := SEARCH_ANSWER_ACTION.search(resp)) else resp
                         for resp in responses_str]

        if self.config.no_think_rl:
            raise ValueError('stop')
            # if no_think_rl is enabled, only keep action in the str
            actions, _ = self.env.postprocess_predictions(responses_str)
            responses_str=[f"<answer>{envs[idx].ACTION_LOOKUP[action]}</answer>" for idx, action in enumerate(actions)]
            print("RESPONSES:", responses_str)
        if with_offsets:
            responses, offsets = self._batch_tokenize(responses_str, with_offsets=True)
            return responses, responses_str, offsets
        return self._batch_tokenize(responses_str), responses_str

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Process next observations from environment."""
        
        next_obs_ids = self.tokenizer(
            next_obs, 
            padding='longest',
            return_tensors='pt',
            add_special_tokens=False,  # Prevents adding special tokens
        )['input_ids']

        if next_obs_ids.shape[1] > self.config.max_obs_length:
            print(f"[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, {next_obs_ids.shape[1]} & {self.config.max_obs_length}")            
            next_obs_ids, _ = self.tensor_fn.convert_pad_structure(next_obs_ids, pad_to_left=False)
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]

        return next_obs_ids

    def _update_rolling_state(self, rollings: DataProto, cur_responses: torch.Tensor, 
                            next_obs_ids: torch.Tensor) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            cur_responses,
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })
        new_rollings.meta_info.update(rollings.meta_info)
        
        return new_rollings

    def _info_masked_concatenate_with_padding(self, 
                prompt: torch.Tensor, 
                prompt_with_mask: torch.Tensor, 
                response: torch.Tensor, 
                info: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=info.dtype, device=info.device) # information mask
            tensors_with_mask.append(info_mask)
        
        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info, sorted_indices

    def _update_right_side(self, right_side: Dict, 
                          cur_responses: torch.Tensor,
                          next_obs_ids: torch.Tensor = None,
                          *,
                          query_steps=None) -> Dict:
        """Update right side state."""
        responses, responses_with_info_mask, sorted_indices = self._info_masked_concatenate_with_padding(
            right_side['responses'],
            right_side['responses_with_info_mask'],
            cur_responses,
            next_obs_ids,
            pad_to_left=False,
        )
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        updated = {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len]}
        if 'search_step_ids' in right_side:
            from stable_search.action_mask import append_search_step_ids

            updated['search_step_ids'] = append_search_step_ids(
                right_side['search_step_ids'], query_steps,
                response_width=cur_responses.shape[1], sorted_columns=sorted_indices, keep_width=max_len,
            )
        return updated

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by num_gpus, pad with first sequence
            then remove padding from output
        """
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)
            
        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        
        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)
        
        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)
        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        return padded_output

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor, *,
                     track_search_actions: bool = False, track_search_metadata: bool = False):
        """Optionally attach row-aligned search metadata to the rollout.

        The position in each row's metadata list is the zero-based search step.
        Documents are the raw hits. Observation IDs are the tokens kept in the
        next rollout input after its observation and rolling-context limits.
        """

        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:]}
        original_right_side = {'responses': initial_input_ids[:, []], 'responses_with_info_mask': initial_input_ids[:, []]}
        search_metadata = None
        if track_search_metadata:
            search_metadata = np.empty(len(gen_batch), dtype=object)
            for row in range(len(gen_batch)):
                search_metadata[row] = []
            track_search_actions = True
        if track_search_actions:
            if not getattr(self.tokenizer, 'is_fast', False):
                raise ValueError('Search action tracking requires a fast tokenizer with offset mappings')
            from stable_search.action_mask import align_executed_searches

            original_right_side['search_step_ids'] = torch.full_like(
                original_right_side['responses'], -1, dtype=torch.long,
            )
        
        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool)
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_search_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        active_num_list = [active_mask.sum().item()]
        first_mask = self.tensor_fn.create_attention_mask(original_left_side['input_ids'])
        rollings = DataProto.from_dict({
            'input_ids': original_left_side['input_ids'],
            'attention_mask': first_mask,
            'position_ids': self.tensor_fn.create_position_ids(first_mask),
        }, meta_info=gen_batch.meta_info.copy())

        # Main generation loop
        for step in range(self.config.max_turns):
            if not active_mask.sum():
                break
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )
            
            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info            
            if track_search_actions:
                responses_ids, responses_str, offsets = self._postprocess_responses(
                    gen_output.batch['responses'], with_offsets=True,
                )
            else:
                responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # Execute in environment and process observations
            query_steps = None
            if track_search_actions:
                execution = self.execute_predictions(
                    responses_str, self.tokenizer.pad_token, active_mask,
                    return_matches=True, return_search_documents=track_search_metadata,
                )
                next_obs, dones, valid_action, is_search, matches = execution[:5]
                if track_search_metadata:
                    documents = execution[5]
                full_offsets = offsets.new_zeros((*responses_ids.shape, 2))
                full_offsets[active_mask] = offsets
                query_steps = align_executed_searches(
                    responses_ids, full_offsets, matches, is_search, valid_search_stats,
                    pad_token_id=self.tokenizer.pad_token_id, special_token_ids=self.tokenizer.all_special_ids,
                )
            else:
                next_obs, dones, valid_action, is_search = self.execute_predictions(
                    responses_str, self.tokenizer.pad_token, active_mask
                )
            
            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            turns_stats[curr_active_mask] += 1
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)

            next_obs_ids = self._process_next_obs(next_obs)
            
            # Update states
            rollings = self._update_rolling_state(
                rollings,
                responses_ids,
                next_obs_ids
            )
            if track_search_metadata:
                # Observations are appended last, then the rolling state keeps its suffix.
                rolling_width = rollings.batch['input_ids'].shape[1]
                for row, executed in enumerate(is_search):
                    if executed:
                        observation_ids = next_obs_ids[row]
                        visible_ids = observation_ids[observation_ids != self.tokenizer.pad_token_id]
                        search_metadata[row].append({
                            'query': matches[row].group(2).strip(),
                            'documents': documents[row],
                            'observation_token_ids': visible_ids[-rolling_width:].tolist(),
                        })
            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
                next_obs_ids,
                query_steps=query_steps,
            )
            
        # final LLM rollout
        if active_mask.sum():
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # # Execute in environment and process observations
            _, dones, valid_action, is_search = self.execute_predictions(
                responses_str, self.tokenizer.pad_token, active_mask, do_search=False
            )

            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)
            

            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
            )
        
        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_search_stats.tolist()
        
        print("ACTIVE_TRAJ_NUM:", active_num_list)
        
        return self._compose_final_output(original_left_side, original_right_side, meta_info, search_metadata)

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict, search_metadata=None) -> DataProto:
        """Compose final generation output."""
        final_output = right_side.copy()
        if 'search_step_ids' in right_side:
            final_output['query_token_mask'] = right_side['search_step_ids'] >= 0
        final_output['prompts'] = left_side['input_ids']
        
        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )
        
        non_tensors = {'search_metadata': search_metadata} if search_metadata is not None else None
        final_output = DataProto.from_dict(final_output, non_tensors=non_tensors)
        final_output.meta_info.update(meta_info)
        
        return final_output

    def execute_predictions(self, predictions: List[str], pad_token: str, active_mask=None, do_search=True,
                            *, return_matches: bool = False, return_search_documents: bool = False):
        """
        Execute predictions across multiple environments.
        NOTE: the function is the actual `step` function in the environment
        NOTE penalty_for_invalid is not included in observation shown to the LLM
        
        Args:
            envs: List of environment instances
            predictions: List of action predictions
            pad_token: Token to use for padding
            
        Returns:
            List of observation strings
        """
        if return_matches:
            cur_actions, contents, matches = self.postprocess_predictions(predictions, return_matches=True)
        else:
            cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []
        
        search_queries = [content for action, content in zip(cur_actions, contents) if action == 'search']
        if return_search_documents and do_search:
            search_results, retrieved_documents = self.batch_search(search_queries, return_documents=True)
        elif do_search:
            search_results = self.batch_search(search_queries)
        else:
            search_results = [''] * len(search_queries)
        assert len(search_results) == len(search_queries)
        documents = [None] * len(predictions) if return_search_documents else None

        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
            else:
                if action == 'answer':
                    next_obs.append('')
                    dones.append(1)
                    valid_action.append(1)
                    is_search.append(0)
                elif action == 'search':
                    if return_search_documents and do_search:
                        documents[i] = retrieved_documents.pop(0)
                    next_obs.append(f'\n\n<information>{search_results.pop(0).strip()}</information>\n\n')
                    dones.append(0)
                    valid_action.append(1)
                    is_search.append(int(do_search))
                else:
                    next_obs.append(f'\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n')
                    dones.append(0)
                    valid_action.append(0)
                    is_search.append(0)
            
        assert len(search_results) == 0
            
        output = (next_obs, dones, valid_action, is_search)
        if return_matches:
            executed_matches = [
                match if do_search and searched else None for match, searched in zip(matches, is_search)
            ]
            output += (executed_matches,)
        if return_search_documents:
            output += (documents,)
        return output

    def postprocess_predictions(self, predictions: List[Any], *, return_matches: bool = False):
        """
        Process (text-based) predictions from llm into actions and validity flags.
        
        Args:
            predictions: List of raw predictions
            
        Returns:
            Tuple of (actions list, validity flags list)
        """
        actions = []
        contents = []
        matches = []
                
        for prediction in predictions:
            if isinstance(prediction, str): # for llm output
                match = SEARCH_ANSWER_ACTION.search(prediction)
                if match:
                    content = match.group(2).strip()  # Return only the content inside the tags
                    action = match.group(1)
                else:
                    content = ''
                    action = None
            else:
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            
            actions.append(action)
            contents.append(content)
            if return_matches:
                matches.append(match)

        if return_matches:
            return actions, contents, matches
        return actions, contents

    def batch_search(self, queries: List[str] = None, *, return_documents: bool = False):
        """
        Batchified search for queries.
        Args:
            queries: queries to call the search engine
        Returns:
            search results which is concatenated into a string
        """
        results = self._batch_search(queries)['result']
        
        observations = [self._passages2string(result) for result in results]
        if not return_documents:
            return observations

        from stable_search.evidence_mapping import valid_id

        documents = []
        for result in results:
            row = []
            for hit in result:
                doc = hit['document']
                if not valid_id(doc.get('id')):
                    raise ValueError('Search metadata tracking requires a valid document ID for every hit')
                row.append({'id': doc['id'], 'contents': doc['contents'], 'title': doc.get('title')})
            documents.append(row)
        return observations, documents

    def _batch_search(self, queries):
        
        payload = {
            "queries": queries,
            "topk": self.config.topk,
            "return_scores": True
        }
        
        return requests.post(self.config.search_url, json=payload).json()

    def _passages2string(self, retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
            
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference
