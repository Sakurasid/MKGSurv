import torch
import numpy as np
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, brier_score, integrated_brier_score
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score, 
    hamming_loss
)


def recall_top_k(batch_treat_risks, labels, k):
    """
    Calculates Recall@K.
    Args:
        batch_treat_risks: Risk scores (Lower is better).
        labels: Ground truth int.
        k: Top-K.
    """
    # 1. 转换格式
    if isinstance(batch_treat_risks, torch.Tensor):
        scores = batch_treat_risks.detach().cpu().numpy()
    else:
        scores = np.array(batch_treat_risks)
        
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    else:
        labels = np.array(labels)

    if scores.ndim == 3:
        scores = scores.reshape(scores.shape[0], -1)
    assert scores.ndim == 2, f"Input scores shape must be (Batch_Size, Num_Classes), but got {scores.shape}"

    if len(scores) != len(labels):
        print(f"[Warning] Length mismatch: risks {len(scores)} vs labels {len(labels)}")
        return 0.0

    hits = 0
    num_samples = len(scores)
    
    # 如果 K 超过类别总数，取类别总数 (避免切片越界虽不报错但逻辑清晰)
    num_classes = scores.shape[1]
    real_k = min(k, num_classes)

    for i in range(num_samples):
        patient_risks = scores[i] # 现在这保证是一个 1D 数组 (num_classes,)
        gt_index = labels[i]
        
        # Risk 越低越好 -> 升序排列 (argsort 默认升序)
        sorted_indices = np.argsort(patient_risks)
        top_k_indices = sorted_indices[:real_k]
        
        # 现在 top_k_indices 是 1D 数组，'in' 操作符能正常工作
        if gt_index in top_k_indices:
            hits += 1
            
    return float(hits / num_samples) if num_samples > 0 else 0.0

def multiple_classification_metrics(logits, labels, with_sigmoid=True):
    """
    计算多标签分类指标 (Multi-Label Classification Metrics)。

    参数:
    logits (list or Tensor): 模型的原始输出 (logits)。
                             预期 shape=(N_samples, N_classes)
                             e.g., [[0.1, -0.2, 0.3], ...]
    labels (list): 真实标签列表, 每个元素是字典。
                   e.g., [{'treatment_type_onehot': [0, 1, 1]}, ...]
    
    返回:
    dict: 包含多项分类指标的字典。
    """
    
    # 1. 预处理输入 (Pre-process Inputs)
    if isinstance(logits, list):
        if not logits:
            # 处理空列表的情况
            logits_tensor = torch.empty(0, 0, dtype=torch.float32)
        else:
            logits_tensor = torch.tensor(logits, dtype=torch.float32)
    else:
        logits_tensor = logits

    # 从字典列表中提取真实标签
    y_true_np = np.array([d['treatment_type_onehot'] for d in labels])

    # 如果输入为空, 返回0值
    if logits_tensor.shape[0] == 0 or y_true_np.shape[0] == 0:
        return {
            "Accuracy": 0.0,
            "Hamming Loss": 1.0,
            "Precision (Macro)": 0.0,
            "Recall (Macro)": 0.0,
            "F1 (Macro)": 0.0,
        }

    # 2. 处理 Logits (Process Logits)
    # 多标签分类：应用 sigmoid 获得每个类别的独立概率
    if with_sigmoid:
        probs = torch.sigmoid(logits_tensor)
    else:
        probs = logits_tensor
    
    # 基于 0.5 的阈值获取硬预测 (0 或 1)
    preds = (probs > 0.5).int()

    # 3. 转换为 NumPy 以便 sklearn 使用
    y_pred_np = preds.detach().cpu().numpy()

    # 4. 计算指标 (Calculate Metrics)
    
    # 准确率 (子集准确率): 预测的标签集与真实标签集完全匹配的比例
    acc = accuracy_score(y_true_np, y_pred_np)

    # 汉明损失: 预测错误的标签比例 (越低越好)
    ham_loss = hamming_loss(y_true_np, y_pred_np)

    # --- Macro-averaged metrics ---
    # (独立计算每个类别的指标, 然后取平均值，平等对待所有类别)
    prec_macro = precision_score(y_true_np, y_pred_np, average='macro', zero_division=0)
    rec_macro = recall_score(y_true_np, y_pred_np, average='macro', zero_division=0)
    f1_macro = f1_score(y_true_np, y_pred_np, average='macro', zero_division=0)

    # 5. 结构化输出
    metrics = {
        "Accuracy": acc,
        "Hamming Loss": ham_loss,
        "Precision (Macro)": prec_macro,
        "Recall (Macro)": rec_macro,
        "F1 (Macro)": f1_macro,
    }

    return metrics


def calculate_brier_score(probs, event_indicators):
    """
    计算 Brier Score (BS)。
    """
    predicted_probs = probs.flatten()
    # event_indicators (1=事件, 0=删失) 被当作二元分类的真实标签
    bs = np.mean((predicted_probs - event_indicators) ** 2)
    return bs


def to_structured_array(labels):
    """
    辅助函数：将 list of dicts 转换为 sksurv 要求的结构化数组
    dtype = [('event', bool), ('time', float)]
    """
    events = [bool(d['label_event']) for d in labels]
    times = [float(d['label_time']) for d in labels]
    
    y_structured = np.zeros(len(labels), dtype={'names': ('event', 'time'),
                                                'formats': ('?', '<f8')})
    y_structured['event'] = events
    y_structured['time'] = times
    return y_structured


def calculate_c_index(event_observed, event_time, risk_scores):
    """
    计算 Harrell's C-index (标准 C-index)
    """
    if not isinstance(event_observed, np.ndarray) or event_observed.dtype != bool:
        event_observed = event_observed.astype(int).astype(bool)

    try:
        ci_tuple = concordance_index_censored(event_observed, event_time, risk_scores)
        return ci_tuple[0]
    except Exception as e:
        print(f"[Harrell C-index Error] {e}")
        return 0.5


def calculate_ipcw_c_index(y_train, y_test, risk_scores):
    """
    计算 Uno's IPCW C-index
    """
    try:
        # Uno's C-index
        uno_c, _, _, _, _ = concordance_index_ipcw(y_train, y_test, risk_scores)
        return uno_c
    except Exception as e:
        print(f"[IPCW C-index Error] {e}")
        return 0.0


def survival_metrics(logits, labels, train_labels=None):
    """
    计算生存分析指标，包含 C-index 和 IPCW C-index。
    """
    if isinstance(logits, list):
        logits = torch.tensor(logits, dtype=torch.float32)
    
    # 1. 准备风险分数
    probs_np = logits.detach().cpu().numpy().flatten()
    
    # 2. 准备 Harrell's C-index 需要的普通数组
    event_times = np.array([label["label_time"] for label in labels])
    event_indicators = np.array([label["label_event"] for label in labels]).astype(bool)
    
    # 计算 Harrell's C-index
    ci_harrell = calculate_c_index(event_indicators, event_times, probs_np)
    
    # 3. 准备 IPCW C-index 需要的结构化数组
    y_test_structured = to_structured_array(labels)
    
    if train_labels is not None:
        y_train_structured = to_structured_array(train_labels)
    else:
        # 如果没给训练集，勉强用测试集代替
        y_train_structured = y_test_structured

    # 计算 IPCW C-index
    ci_ipcw = calculate_ipcw_c_index(y_train_structured, y_test_structured, probs_np)
    
    # 4. 返回结果
    return {
        "C-Index": ci_harrell,
        "C-Index-IPCW": ci_ipcw
    }

# class BreslowEstimator:
#     """
#     基于训练集的 Logits 和真实标签，拟合 Breslow 基线生存函数。
#     用于将测试集的 Risk Scores (Logits) 转换为具体时间点的生存概率。
#     """
#     def __init__(self):
#         self.baseline_survival_ = None
#         self.times_ = None

#     def fit(self, logits_train, y_train_structured):
#         times = y_train_structured['time']
#         events = y_train_structured['event']
#         # Cox 模型中: risk = exp(logits)
#         risk_scores = np.exp(logits_train)

#         # 获取发生事件的独特时间点并排序
#         unique_times = np.sort(np.unique(times[events]))
#         h0 = np.zeros(len(unique_times))

#         # 计算每个事件时间点的基线风险
#         for i, t in enumerate(unique_times):
#             at_risk = times >= t
#             events_at_t = (times == t) & events
#             if np.sum(at_risk) > 0:
#                 h0[i] = np.sum(events_at_t) / np.sum(risk_scores[at_risk])

#         # 累积基线风险
#         H0 = np.cumsum(h0)
#         # 基线生存概率
#         self.baseline_survival_ = np.exp(-H0)
#         self.times_ = unique_times

#     def predict_survival_function(self, logits_test, target_times):
#         """
#         预测测试集在 target_times 这些时间点上的生存概率矩阵
#         """
#         risk_scores = np.exp(logits_test)
        
#         # 插值获取目标时间点上的基线生存概率
#         # 如果目标时间早于第一次事件，生存率为 1.0；如果晚于最后一次事件，保持最后的生存率
#         S0_t = np.interp(target_times, self.times_, self.baseline_survival_, left=1.0, right=self.baseline_survival_[-1])
        
#         # 核心公式：S(t|x) = S_0(t)^exp(h(x))
#         # S0_t shape: (num_times,), risk_scores shape: (N,)
#         # 输出 shape: (N, num_times)
#         surv_probs = np.power(S0_t.reshape(1, -1), risk_scores.reshape(-1, 1))
#         return surv_probs

# def survival_metrics(logits, labels, train_logits=None, train_labels=None):
#     """
#     计算生存分析指标，包含 C-index, IPCW C-index, Time-dependent Brier Score 和 IBS。
    
#     参数:
#     logits: 测试集模型输出 (N,)
#     labels: 测试集真实标签 [{'label_time': t, 'label_event': e}, ...]
#     train_logits: 训练集模型输出 (用于计算基线生存率，计算严谨BS必须)
#     train_labels: 训练集真实标签
#     """
#     # === 修复：兼容 List, NumPy Array 和 PyTorch Tensor ===
#     if isinstance(logits, torch.Tensor):
#         probs_np = logits.detach().cpu().numpy().flatten()
#     elif isinstance(logits, np.ndarray):
#         probs_np = logits.flatten()
#     elif isinstance(logits, list):
#         probs_np = np.array(logits).flatten()
#     else:
#         probs_np = np.array(logits).flatten()
    
#     event_times = np.array([label["label_time"] for label in labels])
#     event_indicators = np.array([label["label_event"] for label in labels]).astype(bool)
    
#     # 1. C-Index
#     ci_harrell = calculate_c_index(event_indicators, event_times, probs_np)
    
#     # 2. IPCW C-Index
#     y_test_structured = to_structured_array(labels)
#     y_train_structured = to_structured_array(train_labels) if train_labels is not None else y_test_structured
#     ci_ipcw = calculate_ipcw_c_index(y_train_structured, y_test_structured, probs_np)
    
#     metrics_dict = {
#         "C-Index": ci_harrell,
#         "C-Index-IPCW": ci_ipcw
#     }

#     # 3. Brier Score 家族 (需要训练集数据来拟合基线生存曲线)
#     if train_logits is not None and train_labels is not None:
#         if isinstance(train_logits, list) or isinstance(train_logits, torch.Tensor):
#             if isinstance(train_logits, torch.Tensor):
#                 train_logits_np = train_logits.detach().cpu().numpy().flatten()
#             else:
#                 train_logits_np = np.array(train_logits).flatten()
#         else:
#             train_logits_np = train_logits
            
#         # 拟合 Breslow 估计器
#         estimator = BreslowEstimator()
#         estimator.fit(train_logits_np, y_train_structured)
        
#         # 确定评估的时间点
#         # sksurv 要求评估的时间点必须在测试集观察到的时间范围内
#         min_time = y_test_structured['time'].min()
#         max_time = y_test_structured['time'][y_test_structured['event']].max() # 最大事件时间
        
#         # 避免边界问题，稍微向内缩进一点
#         min_time = max(min_time, y_train_structured['time'].min()) + 1e-5
#         max_time = min(max_time, y_train_structured['time'].max()) - 1e-5
        
#         if max_time > min_time:
#             # 定义临床关键时间节点 (假设你的时间单位是天)
#             # 例如: 1年(365天), 3年(1095天), 5年(1825天)
#             clinical_times = [365.0, 1095.0, 1825.0]
#             valid_clinical_times = [t for t in clinical_times if min_time < t < max_time]
            
#             # 为了计算 IBS，需要生成一系列均匀分布的时间点
#             eval_times = np.linspace(min_time, max_time, 100)
            
#             # 将需要评估的时间点合并
#             all_target_times = np.sort(np.unique(np.concatenate([valid_clinical_times, eval_times])))
            
#             # 计算生存概率矩阵 shape: (N_test, len(all_target_times))
#             surv_probs_matrix = estimator.predict_survival_function(probs_np, all_target_times)
            
#             try:
#                 # 调用 sksurv 计算 Brier Score
#                 times, brier_scores = brier_score(y_train_structured, y_test_structured, surv_probs_matrix, all_target_times)
                
#                 # 记录特定临床时间点的 BS (Time-dependent BS)
#                 for ct in valid_clinical_times:
#                     # 找到最近的时间点索引
#                     idx = np.argmin(np.abs(times - ct))
#                     year = int(ct // 365)
#                     metrics_dict[f"BS_{year}Yr"] = brier_scores[idx]
                
#                 # 计算 IBS
#                 ibs = integrated_brier_score(y_train_structured, y_test_structured, surv_probs_matrix, times)
#                 metrics_dict["IBS"] = ibs
                
#             except Exception as e:
#                 print(f"[Brier Score Error] {e}")
#         else:
#             print("[Warning] 测试集时间跨度不足，无法计算 Brier Score")

#     return metrics_dict