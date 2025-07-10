import os
import uvicorn

# Determina qual modelo/app carregar. O padrão é "gemma".
# Você pode definir a variável de ambiente MODEL_CHOICE como "flan" ou "gemma".
MODEL_CHOICE = os.environ.get("MODEL_CHOICE", "gemma").lower()

selected_app_module_name = ""

if MODEL_CHOICE == "flan":
        from main_flan import app as selected_app
        selected_app_module_name = "main_flan"
        print(f"INFO:     API do Flan-T5 (main_flan.py) selecionada.")
elif MODEL_CHOICE == "gemma":
        from main_gemma import app as selected_app
        selected_app_module_name = "main_gemma"
        print(f"INFO:     API do Gemma (main_gemma.py) selecionada.")


# A variável 'app' é o que o Uvicorn procurará se você executar 'uvicorn main:app'
app = selected_app

if __name__ == "__main__":
    # Este bloco é executado se você rodar 'python main.py'
    # Para que o --reload funcione bem com 'python main.py',
    # é melhor passar a string do app para uvicorn.run.
    # Ex: uvicorn.run(f"{selected_app_module_name}:app", host="0.0.0.0", port=8000, reload=True)
    # No entanto, para simplicidade e consistência com 'uvicorn main:app',
    # passaremos o objeto app diretamente. O reload é mais robusto com 'uvicorn main:app --reload'.
    print(f"INFO:     Iniciando Uvicorn para a API do {MODEL_CHOICE.upper()}...")
    uvicorn.run(app, host="0.0.0.0", port=8000)

