from pathlib import Path

import pandas as pd


COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "class",
]


# Ajoute les en-tetes NSL-KDD et cree la cible binaire exploitee par les scripts.
def convert(source: Path, destination: Path) -> None:
    frame = pd.read_csv(source, header=None)
    if frame.shape[1] == len(COLUMNS) + 1:
        frame = frame.iloc[:, :-1]
    if frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{source}: {frame.shape[1]} colonnes au lieu de {len(COLUMNS)}")
    frame.columns = COLUMNS
    frame["class"] = frame["class"].astype(str).str.rstrip(".")
    frame["class_binary"] = (frame["class"] != "normal").astype(int)
    frame.to_csv(destination, index=False)
    print(f"{destination}: {len(frame)} lignes")


# Prepare les fichiers train/test NSL-KDD avec colonnes nommees.
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    datasets = root / "Contenue Memoire" / "Datasets"
    convert(
        datasets / "NSL_KDD_Train.csv",
        datasets / "NSL_KDD_Train_with_headers.csv",
    )
    convert(
        datasets / "NSL_KDD_Test.csv",
        datasets / "NSL_KDD_Test_with_headers.csv",
    )


if __name__ == "__main__":
    main()
