from abc import ABC, abstractmethod
from multiprocess.pool import ThreadPool, Pool
from typing import Callable
from typing import Union, List, Tuple, Optional, Dict

import numpy as np


class PerturbationBasedAttribution(ABC):
    def __init__(self, tokenization_fn: Callable[[str, Optional[dict]], Union[List[str], List[List[Tuple[int, int]]]]]):
        self.tokenization_fn = tokenization_fn

    @abstractmethod
    def attribute(self, prompt: str, cntxt: Optional[Dict] = None) -> [str, list[dict]]:
        pass

    def _perturbate_prompt(self, prompt: str, cntxt: Optional[Dict] = None) -> Union[
        List[str], List[List[Tuple[int, int]]]]:
        tokenized_prompt = self.tokenization_fn(prompt, cntxt)
        perturbed_prompts = []
        if all(isinstance(item, str) for item in tokenized_prompt):
            """case for Chinese team"""

            for token_id, masked_token in enumerate(tokenized_prompt):
                tokenized_perturbed_prompt = tokenized_prompt[:token_id] + tokenized_prompt[token_id + 1:]
                perturbed_prompts.append(("".join(tokenized_perturbed_prompt), masked_token, -1))

        elif all(isinstance(sublist, list) and all(isinstance(item, tuple) for item in sublist) for sublist in
                 tokenized_prompt):

            """ For our S4 team"""
            for index, masked_sub_list in enumerate(tokenized_prompt):
                if len(masked_sub_list) == 0:
                    continue
                else:
                    for mask_char_pos in masked_sub_list:
                        if len(mask_char_pos) == 2:
                            start = mask_char_pos[0]
                            end = mask_char_pos[1]
                            if start >=0 and start <len(prompt) and end <=len(prompt):
                                tokenized_perturbed_prompt = prompt[:start] + prompt[end:]
                                perturbed_prompts.append(
                                    ("".join(tokenized_perturbed_prompt), prompt[start:end], index))
                            else:
                                raise IndexError("Index out of range error !")
                        else:
                            raise TypeError(
                                "We only support two elements in each tuple! That is start point and end point!")
        return perturbed_prompts


class PerturbationLogitAttributionOptions:
    def __init__(self, parallelism: int = 2):
        self.parallelism = parallelism

    def __str__(self):
        return f"PerturbationLogitAttributionOptions(parallelism={self.parallelism})"


class PerturbationLogitAttribution(PerturbationBasedAttribution):
    def __init__(
            self,
            inference_with_logits_fn: Callable[[str], tuple[str, list[dict]]],
            tokenization_fn: Callable[[str], list[str]],
            options: PerturbationLogitAttributionOptions,
    ):
        super().__init__(tokenization_fn)
        self.inference_with_logits_fn = inference_with_logits_fn
        self.options = options if options else PerturbationLogitAttributionOptions()

    def attribute(
            self,
            prompt: str,
    ) -> [str, list[dict]]:
        """
        Compute the attribution of each token in the prompt.
        """
        # get the output tokens and their probs for baseline prompt
        baseline_output_probs = []
        baseline_output, baseline_top_probs = self.inference_with_logits_fn(prompt)
        for baseline_top_prob in baseline_top_probs:
            output_token, output_token_logit = list(baseline_top_prob.items())[0]
            baseline_output_probs.append((output_token, np.round(np.exp(output_token_logit), decimals=5)))

        # Generated perturbed prompts by removing each token from the prompt
        perturbed_inputs = self._perturbate_prompt(prompt)

        # Get the top logprobs for each perturbed prompt
        with Pool(self.options.parallelism) as pool:
            top_logprobs_fn_params = [(perturbed_input,) for (perturbed_input, _) in perturbed_inputs]
            # pool.starmap guarantees the order and the length of the outputs is the same as the order of the inputs
            perturbed_top_logprobs = pool.starmap(self.inference_with_logits_fn, top_logprobs_fn_params)
            perturbed_top_logprobs = [top_logprobs for (_, top_logprobs) in perturbed_top_logprobs]

        attributions = []
        for masked_token_top_logprobs in perturbed_top_logprobs:
            masked_prompt_attribution = []
            for output_token_idx, (output_token, _) in enumerate(baseline_output_probs):
                if (
                        output_token_idx < len(masked_token_top_logprobs)
                        and output_token in masked_token_top_logprobs[output_token_idx]
                ):
                    logit = masked_token_top_logprobs[output_token_idx][output_token]
                    prob = np.round(np.exp(logit), decimals=5)
                else:
                    prob = 0
                masked_prompt_attribution.append(prob)
            attributions.append(masked_prompt_attribution)

        sum_attributes = np.array(attributions).sum(axis=1) / len(baseline_output_probs)
        importance_scores = 1 - sum_attributes
        normalized_importance_scores = importance_scores / sum(importance_scores)

        token_scores = [
            {"token": token, "score": score}
            for (_, token), score in zip(perturbed_inputs, normalized_importance_scores)
        ]

        return baseline_output, token_scores


class PerturbationSimilarityAttributionOptions:
    def __init__(self, inference_parallelism: int = 2, embedding_parallelism: int = 2,
                 parallelization_method: str = "process"):
        self.inference_parallelism = inference_parallelism
        self.embedding_parallelism = embedding_parallelism
        self.parallelization_method = parallelization_method

    def __str__(self):
        return f"SimilarityBasedExplainableModelOptions(inference_parallelism={self.inference_parallelism}, " \
               f"embedding_parallelism={self.embedding_parallelism}, parallelization_method={self.parallelization_method})"


class PerturbationSimilarityAttribution(PerturbationBasedAttribution):
    def __init__(self, inference_fn: Callable[[str, Optional[dict]], str],
                 embedding_fn: Callable[[str, Optional[dict]], list],
                 tokenization_fn: Callable[[str, Optional[dict]], Union[List[str], List[List[Tuple[int, int]]]]],
                 options: PerturbationSimilarityAttributionOptions):
        super().__init__(tokenization_fn)
        self.inference_fn = inference_fn
        self.embedding_fn = embedding_fn
        self.options = options if options else PerturbationSimilarityAttributionOptions()

    def attribute(self, prompt: str, cntxt: Optional[Dict] = None) -> [str, list[dict]]:
        perturbed_inputs = self._perturbate_prompt(prompt, cntxt)
        if len(perturbed_inputs) <= 1:
            baseline_output = self.inference_fn(prompt)
            return baseline_output, [{"token": token, "score": 1.0, "selected_index": index} for (_, token, index) in
                                     perturbed_inputs]

        perturbed_inputs.append((prompt, "", -1))

        execution_pool_func = Pool
        if self.options.parallelization_method == "thread":
            execution_pool_func = ThreadPool

        with execution_pool_func(self.options.inference_parallelism) as pool:
            params = [(perturbed_input,) for (perturbed_input, _, _) in perturbed_inputs]
            # pool.starmap guarantees the order and the length of the outputs is the same as the order of the inputs
            perturbed_outputs = pool.starmap(self.inference_fn, params)

        with execution_pool_func(self.options.embedding_parallelism) as pool:
            params = [(perturbed_output,) for perturbed_output in perturbed_outputs]
            perturbed_embeddings = pool.starmap(self.embedding_fn, params)

            perturbed_embeddings = [np.asarray(candidate_embeddings, dtype=np.float32) for candidate_embeddings in
                                    perturbed_embeddings]

            baseline_output = perturbed_outputs.pop()
            baseline_embeddings = perturbed_embeddings.pop()

        similarities = []
        for candidate_embeddings in perturbed_embeddings:
            similarity = np.dot(baseline_embeddings, candidate_embeddings) / (
                    np.linalg.norm(baseline_embeddings) * np.linalg.norm(candidate_embeddings))
            similarities.append(1 - similarity)
        if sum(similarities) == 0:
            raise ValueError("sum should not be zero!!")
        normalized_importance_scores = similarities / sum(similarities)
        token_scores = [
            {"token": token, "score": float(score), "selected_index": index}
            for (_, token, index), score in zip(perturbed_inputs, normalized_importance_scores)
        ]
        return baseline_output, token_scores
