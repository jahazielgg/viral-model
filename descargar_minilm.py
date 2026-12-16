"""Descarga los pesos públicos. Los videos y transcripciones se procesan localmente."""
import hashlib
from urllib.request import urlretrieve
from modelo import OUT

BASE='https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/'
ARCHIVOS={
    'tokenizer.json':('tokenizer.json','2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'),
    'model.onnx':('onnx/model_qint8_arm64.onnx','783fea82d71a58179b830a4dbd2d58447e640609e98eedf9ffa12622d375a672')
}


if __name__=='__main__':
    carpeta=OUT/'minilm'
    carpeta.mkdir(exist_ok=True,parents=True)
    for nombre,(ruta,huella) in ARCHIVOS.items():
        dest=carpeta/nombre
        temp=dest if dest.exists() else dest.with_suffix('.part')
        if not dest.exists():
            urlretrieve(BASE+ruta,temp)
        with temp.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=huella:
                raise ValueError(f'Cambió el archivo de referencia {nombre}')
        if temp!=dest:
            temp.replace(dest)
