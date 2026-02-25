Ejecutar los siguientes comandos en la terminal:

py -3 -m venv .venv 

#si no funciona usar python en lugar de py
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

Importante: Si se tiene una version diferente al python 3.10 se debe cambiar la variable de entorno

deactivate
Remove-Item -Recurse -Force .venv
py -3.10 -m venv .venv
