import tiktoken
from typing import Union,List,Tuple,Optional
from interpretability import LogitBasedExplainableModel, SimilarityBasedExplainableModel, ModelExplainer
from interpretability.utils import aggregate_attributions
from openai import OpenAI
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from matplotlib import colors
import colorsys

load_dotenv()

TOKEN_TEMP = [[(0, 4), (5, 7), (8, 11), (12, 19), (20, 22), (23, 30), (31, 35), (36, 38), (39, 42), (43, 53), (54, 56), (57, 64), (65, 68), (69, 71), (72, 75), (76, 85), (86, 88), (89, 96)]]
SENT_TEMP  = [[(0, 4), (5, 7), (8, 11), (12, 19), (20, 22), (23, 30)],[],[(65, 68), (69, 71), (72, 75), (76, 85), (86, 88), (89, 96)]]
SUB_COMP_TEMP = [[ (5, 7), (8, 11), (20, 22), (23, 30)],[],[(65, 68), (69, 71), (76, 85), (86, 88)]]
COMP_TEMP = [[(0,30)], [(31,64)], [(65,96)]]
boundary_case = [[(0,3)]]


def get_token_positions(text):
    # Tokenize by spaces and track the start and end positions of each word
    positions = []
    current_pos = 0

    for word in text.split():
        start_pos = text.find(word, current_pos)  # Find the start position of the word
        end_pos = start_pos + len(word)  # End position is the start position + length of the word
        positions.append((start_pos, end_pos))  # Store only the positions as a tuple
        current_pos = end_pos  # Update the position for the next word

    return positions

class OpenAILogitBasedExplainableModel(LogitBasedExplainableModel):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = tiktoken.encoding_for_model(model_name)

    def tokenization(self, prompt) -> list[str]:
        tokenized_prompt = []
        for token in self.tokenizer.encode(prompt):
            tokenized_prompt.append(self.tokenizer.decode_single_token_bytes(token).decode("utf-8"))
        return tokenized_prompt

    def inference_with_logits(self, prompt: str) -> [str, list[dict]]:
        response = OpenAI().chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            logprobs=True,
            top_logprobs=20,
            temperature=0.1,
            max_tokens=100,
        ).model_dump()

        output = response["choices"][0]["message"]["content"]
        log_probs = response["choices"][0]["logprobs"]["content"]

        top_logprobs = []
        for token_logprob in log_probs:
            token_probs = {}
            for item in token_logprob["top_logprobs"]:
                token_probs[item["token"]] = item["logprob"]
            top_logprobs.append(token_probs)
        return output, top_logprobs


class OpenAISimilarityBasedExplainableModel(SimilarityBasedExplainableModel):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = tiktoken.encoding_for_model(model_name)

    def tokenization(self, prompt: str, cntxt: Optional[dict] = None) -> Union[List[str], List[List[Tuple[int, int]]]]:
        if cntxt is None: ## for chinese team 
            tokenized_prompt = []
            for token in self.tokenizer.encode(prompt): 
                tokenized_prompt.append(self.tokenizer.decode_single_token_bytes(token).decode("utf-8"))
            return tokenized_prompt
        
        if isinstance(cntxt.get("sentence"),list): ## for test case 
            tokenized_prompt = cntxt.get("sentence")
            return tokenized_prompt
        sent_temp = get_token_positions(cntxt.get("sentence")) ## for get dict 
        tokenized_prompt = [sent_temp]

        return tokenized_prompt
 

    def inference(self, prompt: str, cntxt: Optional[dict] = None) -> str:
        response = OpenAI().chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.1,
            max_tokens=100,
        ).model_dump()

        output = response["choices"][0]["message"]["content"]
        return output

    def embeddings(self, output: str, cntxt: Optional[dict] = None) -> list:
        embedding_input = output.replace("\n", " ")
        embeddings = OpenAI().embeddings.create(input=[embedding_input], model="text-embedding-3-small").data[
            0].embedding
        return embeddings


def display_results(results):
    output = results[0]

    print(f"Output: {output}")
    print(f"Importance: {results[1]}")

    html_raw = "<span>Prompt: </span>"

    tokens = []
    attributions = []
    for item in results[1]:
        token = item["token"]
        attribute = item["score"]
        if "\n" in token:
            token = token.replace("\n", "<br>")
        if "</" in token:
            token = token.replace("</", "&lt;/")
        tokens.append(token)
        attributions.append(attribute)

    total_colors = calculate_total_hex_color_dict(attributions)

    for token, token_attribute in zip(tokens, attributions):
        html_raw += highlighter(word=token,
                                attribution_value=token_attribute,
                                colors=total_colors)

    html_raw += "</br><span> Output: " + output + "</span></br>"
    with open("output.html", "w") as file:
        file.write(html_raw)


def highlighter(word, attribution_value, colors):
    _att_hex = colors[attribution_value]
    return '<span style="background-color:' + _att_hex + '">' + word + '</span>'


def calculate_total_hex_color_dict(total_attributes):
    total_colors = dict()
    _cmap = plt.get_cmap("coolwarm")
    _norm = colors.Normalize(vmin=min(total_attributes), vmax=max(total_attributes))

    for attribute in total_attributes:
        if attribute not in total_colors:
            _hex_color = colors.to_hex(_cmap(_norm(attribute)))
            _rgb_color = colors.ColorConverter.to_rgb(_hex_color)
            _h, _l, _s = colorsys.rgb_to_hls(*_rgb_color)
            _clear_rgb_color = colorsys.hls_to_rgb(_h, min(1, _l * 1.1), _s)
            total_colors[attribute] = colors.to_hex(_clear_rgb_color)

    return total_colors


if __name__ == "__main__":
    prompt = "What is the capital of France? What is the population of France? Who is the President of France?"
    # prompt = "Write a story about a dragon that lives in a cave."
    cntxt_dict = {
        "sentence":prompt

    }
    boundary={
        "sentence": boundary_case
    }

    openai_model = OpenAISimilarityBasedExplainableModel("gpt-4o")
    output, results = ModelExplainer(openai_model).attribute("cat",boundary) 
    print(f"boundary case {output}")
    sent_temp = openai_model.tokenization(prompt=prompt,cntxt=cntxt_dict)
    assert TOKEN_TEMP == sent_temp ## check the passed parameters is processed.

    output, results = ModelExplainer(openai_model).attribute(prompt,None)## for Chinese Software team
    print(f"Chinese team {results}")
    words_level = {
        "sentence":TOKEN_TEMP
    }
    output, results = ModelExplainer(openai_model).attribute(prompt,words_level)  ##  for tokens level
    print(f"words_level results:{results}")
    sub_components_level = {
        "sentence":SUB_COMP_TEMP
    }
    output, results = ModelExplainer(openai_model).attribute(prompt,sub_components_level)## for sub componets and sentences level 
    print(f"sub_components results:{results}")  
    sentences_level = {
        "sentence":SENT_TEMP
    }
    output, results = ModelExplainer(openai_model).attribute(prompt,sentences_level) ## sentences level 
    print(f"sentences_level results:{results}")  

    components_level = {
        "sentence":COMP_TEMP
    }
    output, results = ModelExplainer(openai_model).attribute(prompt,components_level)## for components level
    print(f"components_level results:{results}")  




    # display_results(results)
