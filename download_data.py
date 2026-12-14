"""Download the two public datasets from Hugging Face into ./data"""
from huggingface_hub import snapshot_download

# CGI hands, Laurence Moroney (CC BY 2.0)
snapshot_download("skaftenicki/rock-paper-scissors", repo_type="dataset", revision="v1",
                  allow_patterns=["images/batch-000/*", "labels/*", "test/*"], local_dir="data/cgi")
# Real photos with hand boxes, Roboflow Universe "Rock Paper Scissors" (CC BY 4.0)
snapshot_download("Xuban/rock-paper-scissors-roboflow", repo_type="dataset", local_dir="data/real")
