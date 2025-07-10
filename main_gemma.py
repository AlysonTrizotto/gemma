from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


model_path = "./gemma-2b-it"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)


generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

app = FastAPI()

class ItemEntrada(BaseModel):
    entrada: str

@app.post("/gerar-texto")
async def gerar_texto_api(item: ItemEntrada):
    # Geração
    generator_outputs = generator(item.entrada, max_new_tokens=200, do_sample=True, temperature=0.3)
    
    # A saída do pipeline é uma lista com um dicionário: e.g., [{'generated_text': '...'}]
    # É importante verificar se a lista não está vazia e tem o formato esperado.
    if not generator_outputs or not isinstance(generator_outputs[0], dict) or 'generated_text' not in generator_outputs[0]:
        return {"texto_gerado": "Erro: Formato de saída inesperado do gerador."}

    full_generated_text = generator_outputs[0]['generated_text']
    text_to_return = full_generated_text
    

    if full_generated_text.startswith(item.entrada):
        text_to_return = full_generated_text.replace(item.entrada, "", 1).strip()
        
    return {"texto_gerado": text_to_return}