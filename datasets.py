"""
Dataset loader – 파일 기반 로더
─────────────────────────────────────────────────────────────────
모든 데이터셋은 dataset/{name}/ 폴더 안의 두 파일로 구성됩니다.

  network.dat   : edge list (한 줄에 node_id1 node_id2, 공백/탭 구분)
  community.dat : 커뮤니티 정보 (아래 두 가지 포맷 자동 감지)
                  [포맷 A] node_id  community_id   (한 노드씩)
                  [포맷 B] node_id1 node_id2 ...   (한 줄 = 한 커뮤니티)
                  * cora, citeseer 는 포맷 B 사용

community.dat 이 없으면 ground_truth = None 으로 반환합니다.
"""

import os
import networkx as nx
from typing import Optional, Tuple, Dict

_DATA_ROOT = os.path.join(os.path.dirname(__file__), "dataset")

# community.dat 포맷 B (한 줄 = 한 커뮤니티) 를 사용하는 데이터셋
_LINE_COMMUNITY_DATASETS = {}


def load_dataset(name: str) -> Tuple[nx.Graph, Optional[Dict]]:
    """
    dataset/{name}/network.dat 과 community.dat 을 읽어
    (G, ground_truth) 를 반환합니다.
    ground_truth: {node_id: community_id} 또는 None
    """
    name = name.lower()
    folder = os.path.join(_DATA_ROOT, name)

    net_path  = os.path.join(folder, "network.dat")
    comm_path = os.path.join(folder, "community.dat")

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"데이터셋 폴더가 없습니다: {folder}\n"
            f"  dataset/{name}/network.dat  과  community.dat 을 준비해주세요."
        )
    if not os.path.isfile(net_path):
        raise FileNotFoundError(
            f"네트워크 파일이 없습니다: {net_path}"
        )

    # ── 그래프 로드 ─────────────────────────────────────────────
    G = nx.Graph()
    with open(net_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
            # 노드 id를 정수로 변환 (가능하면)
            try:
                u, v = int(u), int(v)
            except ValueError:
                pass
            G.add_edge(u, v)

    # ── 커뮤니티 로드 ────────────────────────────────────────────
    if not os.path.isfile(comm_path):
        return G, None

    gt: Dict = {}
    use_line_format = (name in _LINE_COMMUNITY_DATASETS)

    # 포맷 자동 감지: 첫 번째 유효 줄의 토큰 수가 3개 이상이면 포맷 B
    if not use_line_format:
        with open(comm_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("%"):
                    continue
                if len(line.split()) >= 3:
                    use_line_format = True
                break

    with open(comm_path, encoding="utf-8") as f:
        for cid, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue

            if use_line_format:
                # 포맷 B: 한 줄 = 한 커뮤니티, 공백으로 구분된 node_id들
                for token in line.split():
                    try:
                        node = int(token)
                    except ValueError:
                        node = token
                    gt[node] = cid
            else:
                # 포맷 A: node_id  community_id
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    node = int(parts[0])
                    comm = int(parts[1])
                except ValueError:
                    node, comm = parts[0], parts[1]
                gt[node] = comm

    return G, (gt if gt else None)
