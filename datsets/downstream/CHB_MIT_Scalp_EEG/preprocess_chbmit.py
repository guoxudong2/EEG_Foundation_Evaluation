"""
从 CHB-MIT  preictal 和 interictal 样本，
保存每个 segment 的起始时间戳（t0）和每个病人完整的 seizure_times 列表。

输出到 processed_data/ 子目录下：
  {pid}_X.npy            # (N, C, T_fixed)
  {pid}_y.npy            # (N,)
  {pid}_t0.npy           # (N,)  – 每个样本在全局时间轴上的起始秒数（以第一条 EDF 为时间零点）
  {pid}_seizure_times.npy  # (M,) – lead seizure开始时刻列表（单位：秒）
"""

from __future__ import annotations
import os, csv, re
import numpy as np
import mne
from typing import List, Tuple, Dict
from collections import Counter
from collections import defaultdict
import pandas as pd

SFREQ = 256        # 采样率 256 Hz
WINDOW_SIZE = 4    # 每个样本长度 4 秒
PREICTAL_STRIDE = 2    # preictal 区域采样步长 2 秒（50% overlap）
INTERICTAL_STRIDE = 4  # interictal 区域采样步长 4 秒（no overlap）
PREICTAL_LEN = 1800    # 30 分钟 = 1800 s
RESERVE_TIME = 60      # 保留区（reserve time）= 60 s
POSTICTAL_LEN = 14400  # 4 小时 = 14400 s
LEAD_LEN = 1800        # 30 分钟 = 1800 s，用于“聚簇”判断

TARGET_CH = [
    'FP1-F7','F7-T7','T7-P7','P7-O1','FP1-F3','F3-C3','C3-P3','P3-O1',
    'FP2-F4','F4-C4','C4-P4','P4-O2','FP2-F8','F8-T8','T8-P8-0','P8-O2',
    'FZ-CZ','CZ-PZ','P7-T7','T7-FT9','FT9-FT10','FT10-T8','T8-P8-1'
]
N_CH = len(TARGET_CH)  # 23

# ---------- 会话级(edf级) z-score ----------
def zscore_session(data: np.ndarray) -> np.ndarray:
    """
    对整条 EDF 记录按通道做 (x-μ)/σ 归一化，\
    把不同会话的幅值漂移拉回到同一尺度。
    """
    mean = data.mean(axis=1, keepdims=True)
    std  = data.std (axis=1, keepdims=True) + 1e-8
    return (data - mean) / std

def read_summary(summary_path: str) -> Dict[str, List[Tuple[int,int]]]:
    """
    返回每个 EDF 文件里真正发作的(开始, 结束)秒数：{"chb01_03.edf": [(2996, 3036), (xxx,xxx)], ...}
    """
    seizure_info: Dict[str, List[Tuple[int,int]]] = {}
    current_file: str | None = None

    with open(summary_path, 'r') as f:
        for line in f:
            if line.startswith("File Name:"):
                current_file = line.split()[-1]  # "chb01_03.edf"
            elif "Number of Seizures" in line:
                seizure_info[current_file] = []
            elif re.match(r"Seizure \d* *Start Time", line):
                start_time = int(re.findall(r'\d+', line)[-1])
            elif re.match(r"Seizure \d* *End Time", line):
                end_time = int(re.findall(r'\d+', line)[-1])
                seizure_info[current_file].append((start_time, end_time))
    print(f"[read_summary] seizure_info = {seizure_info}")
    return seizure_info

def build_real_offsets(edf_dir: str) -> Dict[str,int]:
    """
    读取每个 .edf 文件的 meas_date，以第一条为零点，
    返回 { "chb01_01.edf": 0, "chb01_02.edf": 1800, ... } 偏移秒数，
    """
    edf_files = sorted([f for f in os.listdir(edf_dir) if f.endswith('.edf')])
    offsets: Dict[str,int] = {}

    # 以列表里第一个文件为参考 t0
    first_raw = mne.io.read_raw_edf(os.path.join(edf_dir, edf_files[0]),
                                    preload=False, verbose=False)
    t0 = first_raw.info['meas_date']
    first_raw.close()

    for fname in edf_files:
        raw = mne.io.read_raw_edf(os.path.join(edf_dir, fname), preload=False, verbose=False)
        t_meas = raw.info['meas_date']
        offset = (t_meas - t0).total_seconds()
        offsets[fname] = int(offset)
        raw.close()

    print(f"[build_real_offsets] offsets = {offsets}")
    return offsets

# 3) 聚簇：如果“上一次发作结束 + LEAD_LEN” > 下一次发作开始，就同簇
def cluster_seizures(times: List[Tuple[int,int]], lead_len: int = LEAD_LEN) -> List[List[Tuple[int,int]]]:
    """
    times: [(s1,e1), (s2,e2), ...] 都是全局秒数 (offset + 本地秒数)
    按照 lead_len (1800s) 将相邻发作聚在一起。
    返回 list of clusters，例如：
      [
        [(100,110), (1400,1450)],   # 如果 110 + 1800 > 1400，则同簇
        [(5000,5050)],
        ...
      ]
    """
    if not times:
        return []

    clusters = [[times[0]]]
    last_end = times[0][1]
    for (s,e) in times[1:]:
        if last_end + lead_len > s:
            clusters[-1].append((s,e))
        else:
            clusters.append([(s,e)])
        last_end = e

    print(f"[cluster_seizures] clusters = {clusters}")
    return clusters

def get_label_global(t: int, regions: List[Tuple[str,int,int]]) -> int | None:
    """
    给定一个全局时间点 t，判断它属于哪些区间：
      - 如果落在某个 'pre' 区间里，返回 1
      - 如果落在 'skip' 区间里（ictal + postictal + reserve），返回 None
      - 否则返回 0（interictal）。
    regions: list[ ( 'pre',  start_sec, end_sec ), ( 'skip', start_sec, end_sec ), ... ]
    """
    for tag, s, e in regions:
        if s <= t < e:
            if tag == 'pre':
                return 1
            else:  # 'skip'
                return None
    return 0

# 5) 对单个患者做预处理：按“滑窗采样”收集 (X, y, t0)，对 interictal 做均衡，
def process_patient(edf_dir: str,
                    seizure_info: Dict[str,List[Tuple[int,int]]],
                    save_prefix: str):
    """
      1) 读取各 EDF 全局偏移 offsets
      2) 合并所有 (offset+s, offset+e) → global_seizure_times
      3) 对 global_seizure_times 按 LEAD_LEN 做聚簇 clusters
      4) 生成 label_regions = [('pre', pre_start, pre_end), ('skip', skip_start, skip_end), ...]
         其中：
           pre_start = lead_start - PREICTAL_LEN - RESERVE_TIME
           pre_end   = lead_start - RESERVE_TIME
           skip_start = lead_start - RESERVE_TIME
           skip_end   = tail_end + POSTICTAL_LEN
      5) 依次遍历每个 EDF 文件，做两次滑窗：一次 stride=PREICTAL_STRIDE (label=1)，一次 stride=INTERICTAL_STRIDE(label=0)。
         逐个 segment 计算它的全局起始秒 global_start_sec = offset + start_sec
         然后调用 get_label_global(global_start_sec, label_regions) 决定要不要收录到 X_list, y_list, t0_list。
      6) 把收集好的 X_list（(C, T_var)）都 pad/truncate 到 (C, T_fixed) → X.shape=(N,C,T_fixed)；y.shape=(N,)；t0.shape=(N,)
      7) 保存：
         processed_data/{save_prefix}_X.npy
         processed_data/{save_prefix}_y.npy
         processed_data/{save_prefix}_t0.npy
         processed_data/{save_prefix}_seizure_times.npy
    """
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    t0_list: List[int] = []

    # 1) 读取每个 EDF 文件的全局偏移
    edf_start_times = build_real_offsets(edf_dir)

    # 2) 合并 “offset + start, offset + end” → global_seizure_times
    global_seizure_times: List[Tuple[int,int]] = []
    for edf_file, times in seizure_info.items():
        offset = edf_start_times.get(edf_file, 0)
        for (s,e) in times:
            global_seizure_times.append((offset + s, offset + e))
    global_seizure_times.sort(key=lambda x: x[0])

    # 3) 按 LEAD_LEN（1800s） 做聚簇
    clusters = cluster_seizures(global_seizure_times, LEAD_LEN)
    seizure_to_cluster: Dict[Tuple[int, int], int] = {}
    for cid, cl in enumerate(clusters):
        for seizure in cl:
            seizure_to_cluster[seizure] = cid

    print("\n===== Seizure Cluster Mapping =====")
    for seizure, cid in seizure_to_cluster.items():
        print(f"Seizure {seizure} => Cluster {cid}")
    print("===================================")
    print(f'clusters:{clusters}')
    cluster_id_list: List[int] = []

    # seizure_times: lead seizure的开始秒，评估 event-based
    seizure_times: List[int] = [cl[0][0] for cl in clusters]

    #label_regions先收集所有 pre，再收集所有 skip
    pre_regions: List[Tuple[str, int, int]] = []
    skip_regions: List[Tuple[str, int, int]] = []

    for cl in clusters:
        lead_start, _ = cl[0]
        _, tail_end = cl[-1]

        # -------- preictal --------
        pre_s = lead_start - PREICTAL_LEN - RESERVE_TIME  # -31 min
        pre_e = lead_start - RESERVE_TIME  # -1 min
        pre_regions.append(("pre", pre_s, pre_e))

        # -------- skip：发作前 4h(不含 preictal) --------
        '''skip_pre_s = lead_start - POSTICTAL_LEN  # -4 h
        skip_pre_e = pre_s
        if skip_pre_e > skip_pre_s:
            skip_regions.append(("skip", skip_pre_s, skip_pre_e))'''
        # -------- skip：ictal + postictal + reserve --------
        skip_s = lead_start - RESERVE_TIME  # -1 min
        skip_e = tail_end + POSTICTAL_LEN  # +4 h
        skip_regions.append(("skip", skip_s, skip_e))

    label_regions = pre_regions + skip_regions

    # 遍历每个 EDF 文件，先做 preictal(1) 滑窗，再做 interictal(0) 滑窗
    all_edf_files = sorted([f for f in os.listdir(edf_dir) if f.endswith(".edf")])
    for edf_file in all_edf_files:
        edf_path = os.path.join(edf_dir, edf_file)
        offset = edf_start_times.get(edf_file, 0)  # 该文件在全局时间轴上的秒偏移

        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        # 如果缺少通道就补零
        missing = [ch for ch in TARGET_CH if ch not in raw.ch_names]
        if missing:
            pad = np.zeros((len(missing), raw.n_times))
            raw_add = mne.io.RawArray(pad,
                                      mne.create_info(missing, raw.info['sfreq'], ch_types='eeg'))
            raw.add_channels([raw_add])

        # 保留并按 TARGET_CH 顺序排列
        raw.reorder_channels(TARGET_CH)
        raw.filter(l_freq=1.0, h_freq=60.0, fir_design='firwin', picks='eeg')
        raw.notch_filter(freqs=[60], picks='eeg', notch_widths=6)

        #data = raw.get_data()
        data = zscore_session(raw.get_data())
        dur  = data.shape[1] / SFREQ

        file_y: List[int] = []
        # 两个循环：一次 stride=PREICTAL_STRIDE, label=1；一次 stride=INTERICTAL_STRIDE, label=0
        for (stride, target_label) in [(PREICTAL_STRIDE, 1), (INTERICTAL_STRIDE, 0)]:
            for start_sec in range(0, int(dur - WINDOW_SIZE + 1), stride):
                global_start_sec = offset + start_sec
                # 4) 根据“簇”生成标签区间：preictal 区间 vs skip 区间
                lbl = get_label_global(global_start_sec, label_regions)
                if lbl is None or lbl != target_label:
                    continue

                start_idx = int(start_sec * SFREQ)
                end_idx   = start_idx + int(WINDOW_SIZE * SFREQ)  # WINDOW_SIZE=4s, SFREQ=256 => 1024个点
                segment = data[:, start_idx:end_idx]  # shape = (23, 1024)

                X_list.append(segment.astype(np.float32))
                y_list.append(int(lbl))
                t0_list.append(int(global_start_sec))
                file_y.append(int(lbl))

                if lbl == 1:  # 只给正样本打簇标签
                    cid = next(i for i, cl in enumerate(clusters)
                               if cl[0][0] - PREICTAL_LEN - RESERVE_TIME
                               <= global_start_sec
                               < cl[0][0])

                else:
                    cid=-1
                    for i, cl in enumerate(clusters):
                        lead = cl[0][0]
                        if i == 0:
                            prev_tail_end = -float("inf")  # 第一个 cluster 没有上一个
                        else:
                            prev_tail_end = clusters[i - 1][-1][1] + POSTICTAL_LEN

                        preictal_start = lead - PREICTAL_LEN - RESERVE_TIME

                        if prev_tail_end <= global_start_sec < preictal_start:
                            cid = i  # 归入当前 cluster
                            break
                cluster_id_list.append(cid)
        if file_y:
            c = Counter(file_y)
            print(f"[{edf_file}] => interictal={c.get(0,0)}, preictal={c.get(1,0)}")

        raw.close()

    # 6) 把 (N, C, T_var) pad/truncate 到 (N, C, WINDOW_SIZE×SFREQ)
    T_fixed = WINDOW_SIZE * SFREQ
    fixed_segments: List[np.ndarray] = []
    for seg in X_list:
        if seg.shape[1] < T_fixed:
            pad = np.zeros((seg.shape[0], T_fixed - seg.shape[1]), dtype=seg.dtype)
            seg = np.concatenate([seg, pad], axis=1)
        elif seg.shape[1] > T_fixed:
            seg = seg[:, :T_fixed]
        fixed_segments.append(seg)

    X = np.stack(fixed_segments, axis=0)
    y = np.array(y_list, dtype=np.int64)
    t0 = np.array(t0_list, dtype=np.int64)

    print(f"Before balancing: interictal={np.sum(y==0)}, preictal={np.sum(y==1)}")

    #undersample前备份y和cluster_id_list
    full_cluster_id = cluster_id_list.copy()
    full_labels = np.array(y_list)

    # 保存
    #out_dir = "processed_data_remove_edf_shift_and_cluster_shift"
    out_dir = "preictal_stride_4"
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, f"{save_prefix}_X.npy"), X)
    np.save(os.path.join(out_dir, f"{save_prefix}_y.npy"), y)
    np.save(os.path.join(out_dir, f"{save_prefix}_t0.npy"), t0)
    np.save(os.path.join(out_dir, f"{save_prefix}_seizure_times.npy"),
            np.array(seizure_times, dtype=np.int64))
    cluster_id = np.array(cluster_id_list, dtype=np.int16)
    np.save(os.path.join(out_dir, f"{save_prefix}_cluster.npy"), cluster_id)

    print(f"[process_patient] {save_prefix}  saved: X.npy, y.npy, t0.npy, seizure_times.npy")

    #---------------------------------
    # cluster -> preictal / interictal 数量
    cluster_pre_cnt = defaultdict(int)
    cluster_inter_cnt = defaultdict(int)

    for cid, lbl in zip(full_cluster_id, full_labels):
        if cid == -1:
            continue
        if lbl == 1:
            cluster_pre_cnt[cid] += 1
        else:
            cluster_inter_cnt[cid] += 1

    print("\n===== Cluster Segment Count =====")
    for cid in range(len(clusters)):
        print(f"Cluster {cid}: preictal={cluster_pre_cnt[cid]}, interictal={cluster_inter_cnt[cid]}")
    print("=================================")

    # seizure -> cluster 映射
    seizure_to_cluster: Dict[Tuple[int, int], int] = {}
    for cid, cl in enumerate(clusters):
        for seizure in cl:
            seizure_to_cluster[seizure] = cid

    csv_path = os.path.join(out_dir, f"{save_prefix}_cluster_stats.csv")
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Patient", "Seizure Start", "Seizure End", "Cluster ID"])
        for (s, e), cid in seizure_to_cluster.items():
            writer.writerow([save_prefix, s, e, cid])

        writer.writerow([])
        writer.writerow(["Cluster ID", "Num Preictal", "Num Interictal"])
        for cid in range(len(clusters)):
            writer.writerow([cid, cluster_pre_cnt[cid], cluster_inter_cnt[cid]])

    print(f"[process_patient] {save_prefix}_cluster_stats.csv 已保存。")
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~
    return (np.sum(y==0), np.sum(y==1), clusters, seizure_times)

def export_cluster_stats(processed_dir: str = "processed_data",
                         patient_ids: list[str] | None = None,
                         out_excel: str = "cluster_counts.xlsx") -> None:

    if patient_ids is None:
        patient_ids = [f"chb{str(i).zfill(2)}" for i in range(1, 25)]

    cluster_rows = []
    max_sz_per_cluster = 0

    for pid in patient_ids:
        csv_path = os.path.join(processed_dir, f"{pid}_cluster_stats.csv")
        if not os.path.exists(csv_path):
            continue

        with open(csv_path, newline="") as f:
            rows = list(csv.reader(f))

        seizure_map: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        in_map = False
        for r in rows:
            if len(r) >= 4 and r[0] == "Patient" and r[1] == "Seizure Start":
                in_map = True
                continue
            if in_map:
                if len(r) < 4 or r[0] == "":
                    break
                try:
                    cid = int(r[3])
                    start = int(r[1])
                    end   = int(r[2])
                    seizure_map[cid].append((start, end))
                except ValueError:
                    continue

        header_idx = next(
            (i for i, r in enumerate(rows)
             if len(r) >= 3 and r[0] == "Cluster ID" and r[1] == "Num Preictal"),
            None
        )
        if header_idx is None:
            continue

        for r in rows[header_idx + 1:]:
            if len(r) < 3 or not r[0].strip().isdigit():
                break
            cid        = int(r[0])
            pre_cnt    = int(r[1])
            inter_cnt  = int(r[2])
            sz_pairs   = sorted(seizure_map.get(cid, []))
            max_sz_per_cluster = max(max_sz_per_cluster, len(sz_pairs))

            cluster_rows.append({
                "patient":    pid,
                "cluster_id": cid,
                "preictal":   pre_cnt,
                "interictal": inter_cnt,
                "seizures":   sz_pairs       # [(start,end), ...]
            })

    if not cluster_rows:
        print("[export_cluster_stats] 没找到任何 *_cluster_stats.csv")
        return

    expanded = []
    for rec in cluster_rows:
        row = {
            "patient":    rec["patient"],
            "cluster_id": rec["cluster_id"],
            "preictal":   rec["preictal"],
            "interictal": rec["interictal"],
        }
        for i in range(max_sz_per_cluster):
            s_col = f"seizure_{i+1}_start"
            e_col = f"seizure_{i+1}_end"
            if i < len(rec["seizures"]):
                row[s_col], row[e_col] = rec["seizures"][i]
            else:
                row[s_col], row[e_col] = "", ""
        expanded.append(row)

    df_all = pd.DataFrame(expanded)

    # balanced_clusters & balanced_count
    df_balanced = df_all[(df_all["preictal"] > 0) & (df_all["interictal"] > 0)]
    balanced_cnt = (df_balanced.groupby("patient")["cluster_id"]
                    .nunique()
                    .reindex(patient_ids, fill_value=0)
                    .reset_index()
                    .rename(columns={"cluster_id": "balanced_cluster_count"}))

    balanced_sum = (
        df_balanced
        .groupby("patient")[["preictal", "interictal"]]
        .sum()
        .reindex(patient_ids, fill_value=0)
        .reset_index()
        .rename(columns={
            "preictal": "balanced_preictal_sum",
            "interictal": "balanced_interictal_sum"
        })
    )

    with pd.ExcelWriter(out_excel, engine="xlsxwriter") as writer:
        df_all.to_excel(writer,      index=False, sheet_name="all_clusters")
        df_balanced.to_excel(writer, index=False, sheet_name="balanced_clusters")
        balanced_cnt.to_excel(writer, index=False, sheet_name="balanced_count")
        balanced_sum.to_excel(writer, index=False, sheet_name="balanced_totals")

    print(f"[export_cluster_stats] Excel saved to: {out_excel}")


if __name__ == "__main__":
    base_dir = "./physionet.org/files/chbmit/1.0.0"
    use_summary = True

    patient_ids = ["chb01", "chb04", "chb05", "chb06","chb07", "chb08",
                   "chb09", "chb10", "chb11", "chb13", "chb14", "chb15",
                   "chb17", "chb18","chb19", "chb20", "chb22"]
    #patient_ids = ["chb04"]

    for pid in patient_ids:
        edf_dir = os.path.join(base_dir, pid)
        if not os.path.isdir(edf_dir):
            continue

        summary_path = os.path.join(edf_dir, f"{pid}-summary.txt")
        print(f'summary_path:{summary_path}')
        try:
            if use_summary:
                seizure_info = read_summary(summary_path)
            else:
                seizure_info = read_all_seizure_files(edf_dir) #don't use now, only read summary is enough

            inter_cnt, pre_cnt, clusters, seizure_times = process_patient(
                edf_dir, seizure_info, save_prefix=pid
            )

        except Exception as e:
            print(f"[Error {pid}] 报错如下：")
            import traceback
            traceback.print_exc()

    export_cluster_stats(processed_dir="./processed_data",
                         patient_ids=patient_ids,
                         out_excel="cluster_counts.xlsx")
    print("处理完毕，文件保存在 processed_data/ 目录下。")
