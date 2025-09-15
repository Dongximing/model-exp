# PromptExp

### Build the package

```base
python3 -m build
```
Then, you can find the `.whl` file in the `dist` directory 


### Usage

1. Similarity-based algorithms

```python
# Implement the SimilarityBasedExplainableModel class
from interpretability import SimilarityBasedExplainableModel, ModelExplainer

class YourModel(SimilarityBasedExplainableModel):
    def tokenization(self, prompt: str):
    # return the tokenized prompt

    def inference(self, prompt: str):
    # return the model inference results

    def embeddings(self, output: str):
    # return the embeddings of the output
```

2. Logit-based algorithms
```python
# Implement the ExplainableModel class
from interpretability import LogitBasedExplainableModel, ModelExplainer


class YourModel(LogitBasedExplainableModel):
    def tokenization(self, prompt: str):

    # return the tokenized prompt

    def inference_with_logits(self, x):
    # return the model inference results with logits

```

3. Get the explanation
```python

# retrieve the importance score for each token in the prompt
model = YourModel()
results = ModelExplainer(model).attribute("Your prompt here")
print(results)

```

For more concrete example, please refer to the `example/__init__.py` file.

