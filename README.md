# Embedding-Based Community Detection via Structure-Preserving Graph Rewiring

> 구조 보존형 그래프 재배선을 통한 임베딩 기반 커뮤니티 탐지

---

## 개요

노드 임베딩을 활용하여 그래프 구조를 재구성함으로써 커뮤니티 탐지 성능을 향상시키는 **Embedding-Guided Community Rewiring** 프레임워크입니다.

핵심 아이디어는 다음 세 가지 원칙을 동시에 만족하는 방향으로 그래프를 수정하는 것입니다.

- **Community Reinforcement**: 임베딩 유사도가 높은 노드 쌍 간 엣지 추가
- **Bridge Suppression**: 서로 다른 커뮤니티를 연결하는 브리지 엣지 제거
- **Structure Preservation**: 원래 그래프의 전역·지역 구조 유지 (예산 b 제한)

---

## 프로젝트 구조

```
EmbeddedCD/
├── main.py                  # 메인 실행 파일 (argparser)
├── datasets.py              # 데이터셋 로더
└── embeddings/
    ├── spectral.py          # Laplacian 스펙트럴 임베딩 (baseline)
    ├── node2vec_emb.py      # Node2Vec          (KDD 2016)
    ├── gcn_emb.py           # GCN Autoencoder   (ICLR 2017)
    ├── graphsage_emb.py     # GraphSAGE         (NeurIPS 2017)
    └── gat_emb.py           # GAT               (ICLR 2018)
```

---

## 알고리즘 요약

### 1. Edge Scoring (논문 식 2–5)

임베딩 유사도와 구조 유사도를 결합하여 엣지별 점수를 계산합니다.

```
s_emb(u,v) = cos(z_u, z_v)                          # 식 (2)
s_str(u,v) = |N(u)∩N(v)| / |N(u)∪N(v)|             # 식 (3)

S_add(u,v) = α·s_emb + β·s_str                      # 식 (4) - 엣지 추가
S_del(u,v) = α·(1−s_emb) + β·(1−s_str)             # 식 (5) - 엣지 삭제
```

### 2. Sequential Budgeted Rewiring (논문 식 6–8)

예산 b 내에서 greedy하게 최선의 add/delete 연산을 선택합니다.

```
a_t = argmax( max_{(u,v) ∉ E} S_add(u,v),  max_{(u,v)∈E} S_del(u,v) )
```

---

## 지원 임베딩 방법

| 방법 | 논문 | 특징 |
|------|------|------|
| `spectral` | — | Laplacian 고유벡터, baseline |
| `node2vec` | Grover & Leskovec, KDD 2016 | Biased random walk + Word2Vec |
| `gcn` | Kipf & Welling, ICLR 2017 | GCN Autoencoder (링크 예측 loss) |
| `graphsage` | Hamilton et al., NeurIPS 2017 | Mean aggregation + 비지도 loss |
| `gat` | Veličković et al., ICLR 2018 | Multi-head attention aggregation |

---

## 지원 데이터셋

| 데이터셋 | \|V\| | \|E\| | \|C\| |
|----------|-------|-------|-------|
| `strike` | 43 | 38 | 4 |
| `karate` | 34 | 78 | 2 |
| `mexican` | 68 | 117 | 3 |
| `dolphin` | 97 | 159 | 3 |
| `polbooks` | 105 | 441 | 3 |
| `football` | 218 | 613 | 13 |
| `railway` | 301 | 1,224 | 24 |
| `polblogs` | 1,224 | 19,090 | 3 |
| `citeseer` | 3,327 | 9,464 | 6 |
| `cora` | 2,708 | 10,858 | 7 |
| `pubmed` | 19,717 | 88,676 | 3 |

---

## 설치

```bash
# 기본 의존성
pip install numpy scikit-learn networkx

# GNN 임베딩 (gcn / graphsage / gat)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Node2Vec
pip install gensim

# 커뮤니티 탐지 라이브러리
pip install python-louvain leidenalg igraph infomap
```

---

## 실행 방법

### 기본 실행

```bash
python main.py --dataset karate --embed spectral
```

### 임베딩 방법 변경

```bash
python main.py --dataset karate --embed node2vec --budget 30 --embed_dim 128
python main.py --dataset football --embed gcn --epochs 200 --embed_dim 128
python main.py --dataset cora --embed gat --embed_dim 128 --budget 500
```

### Node2Vec 파라미터 조정

```bash
# BFS-like (community detection에 유리)
python main.py --dataset karate --embed node2vec --p 1.0 --q 0.5

# DFS-like (구조적 유사도 강조)
python main.py --dataset karate --embed node2vec --p 0.5 --q 2.0 --num_walks 20
```

### 모든 방법 비교

```bash
python main.py --dataset karate --embed all --embed_dim 128 --budget 20
```

### 민감도 실험 (전체)

```bash
# node2vec 민감도 (b, alpha, CD 방법 조합)
bash run_sensitivity.sh

# 임베딩 방법 비교 (spectral, node2vec, gcn, graphsage, gat)
bash run_sensitivity_emb.sh
```

### 상세 옵션

```
python main.py --help

옵션:
  --dataset, -d     데이터셋 이름 (default: karate)
  --embed,   -e     임베딩 방법 또는 all (default: spectral)
  --embed_dim       임베딩 차원 d (default: 128)
  --hidden          GNN hidden 차원 (default: 256)
  --epochs          GNN 학습 epoch (default: 200)
  --lr              학습률 (default: 0.001)
  --budget,  -b     최대 엣지 수정 횟수 (default: 30)
  --alpha           임베딩 유사도 가중치 α (default: 0.5)
  --beta            구조 유사도 가중치 β (default: 0.5)
  --top_k_add       엣지 추가 후보 수 (default: 200)
  --walk_length     Node2Vec walk 길이 (default: 80)
  --num_walks       Node2Vec walk 수 (default: 10)
  --p               Node2Vec return 파라미터 (default: 1.0)
  --q               Node2Vec in-out 파라미터 (default: 1.0)
  --verbose, -v     각 rewiring 스텝 출력
  --seed            랜덤 시드 (default: 42)
```

---

## 출력 예시

```
==============================================================
  Embedding-Guided Community Rewiring  (KCC 2026)
==============================================================

  Dataset: KARATE
  |V|=34, |E|=78, |C|=2

  Embedding method : NODE2VEC
  Embedding time   : 0.75s  shape=(34, 128)
  Rewiring done: +4 added, -16 deleted
  Rewiring time    : 0.01s
  Edges: 78 → 66  (Δ=-12)

  Metric             Original      Rewired         Δ
  ──────────────────────────────────────────────────
  modularity           0.4110       0.5594  ↑ 0.1484
  n_comm                    3            5
  NMI                  0.5646       0.5618  ↓ 0.0028
  ARI                  0.5684       0.5562  ↓ 0.0122
```

---

## 평가 지표

| 지표 | 설명 |
|------|------|
| **Modularity (Q)** | 커뮤니티 구조의 품질 (높을수록 좋음) |
| **NMI** | Ground truth 대비 정규화 상호정보량 (0–1) |
| **ARI** | Ground truth 대비 조정 랜드 지수 (0–1) |
| **F1 (pairwise)** | 쌍별 커뮤니티 할당 정확도 |

---

## 참고 문헌

1. Fortunato & Hric, "Community detection in networks: A user guide," *Physics Reports*, 2016.
2. Zhu et al., "Robust graph convolutional networks against adversarial attacks," *KDD*, 2019.
3. Zhou et al., "Graph neural networks: A review of methods and applications," *AI Open*, 2020.
4. Grover & Leskovec, "node2vec: Scalable feature learning for networks," *KDD*, 2016.
5. Kipf & Welling, "Variational graph auto-encoders," *ICLR*, 2017.
6. Hamilton et al., "Inductive representation learning on large graphs," *NeurIPS*, 2017.
7. Veličković et al., "Graph attention networks," *ICLR*, 2018.
