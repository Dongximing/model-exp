from abc import ABC, abstractmethod
from typing import List, Tuple, Union, Optional

from .attribution import PerturbationLogitAttribution, PerturbationLogitAttributionOptions, \
    PerturbationSimilarityAttribution, PerturbationSimilarityAttributionOptions


class LogitBasedExplainableModel(ABC):
    @abstractmethod
    def tokenization(self, prompt) -> list[str]:
        """
        This method should return the tokenized prompt.
        """
        pass

    @abstractmethod
    def inference_with_logits(self, prompt: str) -> [str, list[dict]]:
        """
        This method should return the generated output with a given prompt and
        a list of dictionaries, each containing top_logprobs of an output token at
        corresponding position in the generated text.
        """
        pass


class SimilarityBasedExplainableModel(ABC):
    @abstractmethod
    def tokenization(self, prompt: str, cntxt: Optional[dict] = None) -> Union[List[str], List[List[Tuple[int, int]]]]:
        """
        This method should return the tokenized prompt.
        """
        pass

    @abstractmethod
    def inference(self, prompt: str, cntxt: Optional[dict] = None) -> str:
        """
        This method should return the generated output with a given prompt.
        """
        pass

    @abstractmethod
    def embeddings(self, output: str, cntxt: Optional[dict] = None) -> list:
        """
        This method should return the embedding of the generated output.
        """
        pass


class ModelExplainer:
    def __init__(self, model: Union[LogitBasedExplainableModel | SimilarityBasedExplainableModel]):
        self.model = model

    def attribute(self, prompt: str, cntxt: Optional[dict] = None,
                  options: Union[
                      PerturbationLogitAttributionOptions | PerturbationSimilarityAttributionOptions] = None) -> [
        str, list[dict]]:
        match self.model:
            case LogitBasedExplainableModel():
                return PerturbationLogitAttribution(
                    inference_with_logits_fn=self.model.inference_with_logits,
                    tokenization_fn=self.model.tokenization,
                    options=options
                ).attribute(prompt=prompt)
            case SimilarityBasedExplainableModel():
                return PerturbationSimilarityAttribution(
                    inference_fn=self.model.inference,
                    embedding_fn=self.model.embeddings,
                    tokenization_fn=self.model.tokenization,
                    options=options,
                ).attribute(prompt=prompt, cntxt=cntxt)
            case _:
                raise ValueError(
                    f"Model is not support for explain, expected ExplainableModelLogit, got {type(self.model)}")
