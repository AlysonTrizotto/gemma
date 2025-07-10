from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, T5Tokenizer, T5ForConditionalGeneration

app = FastAPI()

# MODELOS
pt_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-ROMANCE-en")
pt_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ROMANCE-en")

en_pt_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ROMANCE")
en_pt_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ROMANCE")

t5_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base", legacy=False)


class ItemEntrada(BaseModel):
    entrada: str


def translate_pt_to_en(text: str) -> str:
    prefixed_text = f">>en<< {text.strip()}"
    input_ids = pt_en_tokenizer.encode(prefixed_text, return_tensors="pt", truncation=True)
    output_ids = pt_en_model.generate(input_ids, max_length=120)
    return pt_en_tokenizer.decode(output_ids[0], skip_special_tokens=True)



def paraphrase_en(text: str) -> str:
    prompt = (
        f"Replace at least one word in the following sentence with an equivalent synonym, "
        f"keeping the exact same meaning and clarity, without adding or removing any information: {text}"
    )
    input_ids = t5_tokenizer(prompt, return_tensors="pt").input_ids
    outputs = t5_model.generate(input_ids, max_new_tokens=30, min_new_tokens=8)
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)



def translate_en_to_pt(text: str) -> str:
    prefixed_text = f">>pt<< {text.strip()}"
    input_ids = en_pt_tokenizer.encode(prefixed_text, return_tensors="pt", truncation=True)
    output_ids = en_pt_model.generate(input_ids, max_length=120)
    return en_pt_tokenizer.decode(output_ids[0], skip_special_tokens=True)



@app.post("/parafrasear")
async def parafrasear_frase(item: ItemEntrada):
    pt_input = item.entrada.strip()

    en_text = translate_pt_to_en(pt_input)
    en_paraphrased = paraphrase_en(en_text)
    pt_final = translate_en_to_pt(en_paraphrased)

    return {"original": pt_input, "parafraseado": pt_final}
