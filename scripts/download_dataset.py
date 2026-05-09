import os
from huggingface_hub import snapshot_download

def download_v_librasil(repo_id: str, local_dir: str = "data/v-librasil"):
    """
    Baixa o dataset inteiro do Hugging Face (vídeos, annotations.csv, error.csv).
    A API snapshot_download é super inteligente: ela baixa em paralelo e 
    retoma o download de onde parou caso a internet caia.
    """
    print(f"Iniciando download do dataset '{repo_id}'...")
    
    # Cria a pasta data/v-librasil se ela não existir
    os.makedirs(local_dir, exist_ok=True)
    
    # Faz o download focado em repositórios do tipo 'dataset'
    download_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False # Evita problemas com atalhos de sistema no Windows/Linux
    )
    
    print(f"\nDownload concluído com sucesso!")
    print(f"Os arquivos foram salvos em: {os.path.abspath(download_path)}")

if __name__ == "__main__":
    print("--- Download do Dataset V-Librasil (IBMEC SP 2026) ---")
    
    # Solicita o nome exato do repositório onde a equipe fez o upload
    repo_name = input("Digite o nome do repositório no Hugging Face (ex: seu-usuario/v-librasil): ").strip()
    
    if repo_name:
        download_v_librasil(repo_id=repo_name)
    else:
        print("Nome de repositório inválido. Cancelando.")
