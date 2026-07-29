import torch
from torch import nn
from typing import List, Optional, Dict
from einops import rearrange

def masked_mean_pool(embedding: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """
    Performs masked mean pooling on a sequence.
    This is used to aggregate variable-length sequences into a single feature vector.

    Args:
        embedding (torch.Tensor): Input sequence of shape (B, N, D).
        mask (Optional[torch.Tensor]): Boolean or binary mask of shape (B, N), with 1s for valid tokens.

    Returns:
        torch.Tensor: Pooled embedding of shape (B, D).
    """
    if mask is None:
        return embedding.mean(dim=1)
    
    # Ensure mask is float for multiplication and summation
    mask = mask.float().unsqueeze(-1)
    
    # Masked pooling
    summed = (embedding * mask).sum(dim=1)
    # Count non-zero elements in the mask for each batch item to get the sequence length
    count = mask.sum(dim=1)
    # Avoid division by zero for empty sequences
    count = torch.max(count, torch.ones_like(count))
    
    return summed / count


#==============================================================================
# DIMAF FUSION MODULE
#==============================================================================

class CrossAttentionLayer(nn.Module):
    """ Single attention layer in the attention module. """

    def __init__(
            self,
            dim=512,
            dim_head=64,
            heads=1
    ):
        super().__init__()
        self.norm_x = nn.LayerNorm(dim)
        self.norm_y = nn.LayerNorm(dim)
        self.inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)

    
    # def forward(self, x, y, return_attention=False):
    #     x_norm = self.norm_x(x)
    #     y_norm = self.norm_y(y)

    #     # derive query, keys, values 
    #     q = self.to_q(x_norm)
    #     k = self.to_k(y_norm)
    #     v = self.to_v(y_norm)
    #     q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
    #     # regular transformer scaling
    #     q = q * self.scale

    #     einops_eq = '... i d, ... j d -> ... i j'
    #     pre_soft_attn_matrix = torch.einsum(einops_eq, q, k)

    #     attn_matrix = pre_soft_attn_matrix.softmax(dim=-1)

    #     out  = attn_matrix @ v

    #     # merge and combine heads
    #     out = rearrange(out, 'b h n d -> b n (h d)', h=self.heads)

    #     if return_attention:
    #         # Also return the attention weights
    #         return out, attn_matrix.squeeze().detach().cpu()
    
    #     return out
    def forward(self, x, y, mask_y=None, return_attention=False):
        x_norm = self.norm_x(x)
        y_norm = self.norm_y(y)

        q = self.to_q(x_norm)
        k = self.to_k(y_norm)
        v = self.to_v(y_norm)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
        q = q * self.scale

        einops_eq = '... i d, ... j d -> ... i j'
        pre_soft_attn_matrix = torch.einsum(einops_eq, q, k)

        # FIX: 在 Softmax 之前屏蔽掉 Padding Token
        if mask_y is not None:
            # mask_y 的形状是 (B, N_y)。重塑形状以便在 (B, Heads, N_x, N_y) 上广播
            mask_y = mask_y.unsqueeze(1).unsqueeze(2) 
            pre_soft_attn_matrix = pre_soft_attn_matrix.masked_fill(mask_y == 0, -1e9)

        attn_matrix = pre_soft_attn_matrix.softmax(dim=-1)
        out  = attn_matrix @ v
        out = rearrange(out, 'b h n d -> b n (h d)', h=self.heads)

        if return_attention:
            return out, attn_matrix.squeeze().detach().cpu()
    
        return out


# class DistanceCorrelationLoss(nn.Module):
#     """ Distance correlation loss to enforce linear and nonlinear disentanglement. Implemented from Liu, Xiao, et al. "Measuring the biases and effectiveness of content-style disentanglement." arXiv preprint arXiv:2008.12378 (2020)."""
#     def __init__(self, weight_D1=0.5, weight_D2=0.5, epsilon=1e-8):
#         super().__init__()
#         self.weight_D1 = weight_D1
#         self.weight_D2 = weight_D2
#         self.epsilon = epsilon
    
#     def compute_dist_corr(self, x, y):
#         # Compute Euclidean pairwise distance matrices
#         a = torch.cdist(x, x, p=2)
#         b = torch.cdist(y, y, p=2)

#         # Double-centering
#         A = a - a.mean(dim=0, keepdim=True) - a.mean(dim=1, keepdim=True) + a.mean()
#         B = b - b.mean(dim=0, keepdim=True) - b.mean(dim=1, keepdim=True) + b.mean()

#         # Compute distance covariance
#         dcov = (A * B).mean().sqrt()

#         # Compute distance variances
#         dvar_x = (A * A).mean().sqrt()
#         dvar_y = (B * B).mean().sqrt()

#         # Compute distance correlation
#         dcor = dcov / torch.sqrt(dvar_x * dvar_y + self.epsilon) 
#         return dcor

#     def __call__(self, uni_repr_rna, uni_repr_wsi, uni_repr_rna_wsi, uni_repr_wsi_rna):
#         """ Compute the distance correlation loss. """ 
#         shared_repr = torch.concat([uni_repr_wsi_rna, uni_repr_rna_wsi], dim=1)
#         single_repr = torch.concat([uni_repr_rna, uni_repr_wsi], dim=1)

#         # Disentanglement between the modality-specific and modality-shared representations (D2 disentanglement)
#         dcor_D2 = self.compute_dist_corr(shared_repr, single_repr)

#         # Disentanglement between the two modality-specific representations (D1 disentanglement)
#         dcor_D1 = self.compute_dist_corr(uni_repr_rna, uni_repr_wsi)

#         dcor_total = self.weight_D2*dcor_D2 + self.weight_D1*dcor_D1

#         return dcor_total, {'disentanglement_loss': dcor_total, 'disentanglement_D1_loss': dcor_D1, 'disentanglement_D2_loss': dcor_D2}


# class DIMAFFusionModule(nn.Module):
#     """
#     Disentangled and Interpretable Multimodal Attention Fusion module.
#     Based on the DIMAF model from https://github.com/mahmoodlab/DIMAF
#     """

#     def __init__(self, args, embed_dim: int = 512, max_modalities: int = 2) -> None:
#         super().__init__()
        
#         self.args = args
#         self.embed_dim = embed_dim
#         self.max_modalities = max_modalities
        
#         # For simplicity, we assume 2 modalities (like in the original DIMAF: WSI and RNA)
#         self.num_modalities = 2
        
#         # Prototype embedding dimensions
#         self.append_dim = 32
#         self.single_out_dim = embed_dim
#         self.path_proj_dim_new = self.single_out_dim + self.append_dim # 512+32
        
#         # Create prototype embeddings for each modality
#         # In the original DIMAF, these are learned per prototype type (WSI and RNA pathways)
#         # Here we simplify to per-modality embeddings
#         self.modality_embeddings = nn.Parameter(
#             torch.randn(1, self.num_modalities, self.append_dim), 
#             requires_grad=True
#         )
        
#         multi_out_dim = self.single_out_dim // 2

#         # 4 separate attention blocks (as in original DIMAF)
#         self.self_attention_mod1 = CrossAttentionLayer(
#                 dim=self.path_proj_dim_new,
#                 dim_head=multi_out_dim,
#                 heads=1)
        
#         self.self_attention_mod2 = CrossAttentionLayer(
#                 dim=self.path_proj_dim_new,
#                 dim_head=multi_out_dim,
#                 heads=1)

#         self.cross_attention_1to2 = CrossAttentionLayer(
#                 dim=self.path_proj_dim_new,
#                 dim_head=multi_out_dim,
#                 heads=1)

#         self.cross_attention_2to1 = CrossAttentionLayer(
#                 dim=self.path_proj_dim_new,
#                 dim_head=multi_out_dim,
#                 heads=1)
    
#         # Layer normalization
#         self.layer_norm = nn.LayerNorm(multi_out_dim)

#         # Final fusion and projection
#         out_classifier_dim = 4 * multi_out_dim
#         self.fusion_projection = nn.Linear(out_classifier_dim, self.embed_dim)
        
#         # Initialize the distance correlation loss module
#         self.dist_corr_loss = DistanceCorrelationLoss(weight_D1=0.5, weight_D2=0.5)
        
#         print(f"DIMAFFusionModule Params: {sum(p.numel() for p in self.parameters()) / 1e6:.2f}M")

#     def append_modality_embeddings(self, embeddings):
#         """ Append the learnable modality embeddings to each feature. """
#         batch_size = embeddings[0].size(0)
        
#         # Expand modality embeddings for the batch
#         modality_embeddings_exp = self.modality_embeddings.expand(batch_size, -1, -1)
        
#         # Concatenate original embeddings with modality embeddings
#         enhanced_embeddings = []
#         for i, emb in enumerate(embeddings):
#             enhanced_emb = torch.cat([emb, modality_embeddings_exp[:, i:i+1, :].expand(-1, emb.size(1), -1)], dim=-1)
#             enhanced_embeddings.append(enhanced_emb)
        
#         return enhanced_embeddings

#     def disentangled_attention_fusion(self, emb1, emb2):
#         """ Pass through disentangled fusion. """
#         # Self-attention within each modality
#         zp_11 = self.self_attention_mod1(emb1, emb1)
#         zp_22 = self.self_attention_mod2(emb2, emb2)

#         # Cross-attention between modalities
#         zp_12 = self.cross_attention_1to2(emb1, emb2)
#         zp_21 = self.cross_attention_2to1(emb2, emb1)

#         token_nums = [zp_11.size(1), zp_21.size(1), zp_12.size(1), zp_22.size(1)]  # [N1, N2, N1, N2]
#         return zp_11, zp_21, zp_12, zp_22, token_nums

#     def compute_fusion_losses(self, z_11, z_21, z_12, z_22):
#         """计算融合过程中的解耦损失，使用距离相关损失替代正交性损失"""
#         # 使用距离相关损失计算解耦损失
#         dist_corr_loss, loss_components = self.dist_corr_loss(z_11, z_22, z_12, z_21)
        
#         losses = {}
#         losses['disentanglement_loss'] = dist_corr_loss
        
#         return losses

#     def forward(self, embeddings: List[torch.Tensor], masks: List[Optional[torch.Tensor]]) -> Dict:
#         """
#         Forward pass for DIMAF fusion.
        
#         Args:
#             embeddings: List of tensors, each of shape (B, N_i, D) where N_i is the number of tokens for modality i
#             masks: List of masks corresponding to each modality, or None if modality is not present
            
#         Returns:
#             Dictionary with fused embedding and optional loss components
#         """
#         device = embeddings[0].device if embeddings[0] is not None else 'cpu'
        
#         # Filter out None embeddings and corresponding masks
#         present_embeddings = [e for e in embeddings if e is not None]
#         present_masks = [m for e, m in zip(embeddings, masks) if e is not None]
        
#         fusion_losses_dict = {}
        
#         if len(present_embeddings) < 2:
#             # If we don't have at least 2 modalities, we can't do cross-attention
#             # Just pool and concatenate the available modalities
#             pooled_embeddings = []
#             for emb, mask in zip(present_embeddings, present_masks):
#                 pooled_emb = masked_mean_pool(emb, mask)  # (B, D)
#                 pooled_embeddings.append(pooled_emb)
            
#             if len(pooled_embeddings) == 1:
#                 # Only one modality available, expand it
#                 fused_embedding = pooled_embeddings[0]
#             else:
#                 # Concatenate available embeddings
#                 fused_embedding = torch.cat(pooled_embeddings, dim=-1)
#                 # Project to embed_dim if needed
#                 if fused_embedding.size(-1) != self.embed_dim:
#                     fused_embedding = self.fusion_projection(fused_embedding)
#         else:
#             # We have at least 2 modalities, use full DIMAF fusion
#             # For simplicity, we'll use the first two present modalities

#             assert len(present_embeddings) == 2, f"DIMAF Fusion Module Only Support two modalities input." 

#             emb1, emb2 = present_embeddings[0], present_embeddings[1]
#             mask1, mask2 = present_masks[0], present_masks[1]
            
#             # Append modality embeddings
#             enhanced_embeddings = self.append_modality_embeddings([emb1, emb2])
#             enhanced_emb1, enhanced_emb2 = enhanced_embeddings[0], enhanced_embeddings[1]

#             zp_11, zp_21, zp_12, zp_22, token_nums = self.disentangled_attention_fusion(enhanced_emb1, enhanced_emb2)
#             # 直接对每个zp单独归一化，无需拼接再分割
#             zp_11 = self.layer_norm(zp_11)
#             zp_21 = self.layer_norm(zp_21)
#             zp_12 = self.layer_norm(zp_12)
#             zp_22 = self.layer_norm(zp_22)

#             # Pool each attention type using masks if available
#             # For simplicity in this implementation, we're using mean pooling
#             z_11 = masked_mean_pool(zp_11, mask1)  # zp_11对应mod1，用mask1
#             z_21 = masked_mean_pool(zp_21, mask2)  # zp_21对应mod2，用mask2
#             z_12 = masked_mean_pool(zp_12, mask1)  # zp_12对应mod1，用mask1
#             z_22 = masked_mean_pool(zp_22, mask2)  # zp_22对应mod2，用mask2
            
#             # 计算解耦损失
#             fusion_losses_dict = self.compute_fusion_losses(z_11, z_21, z_12, z_22)
            
#             # Concatenate disentangled embeddings
#             disentangled_embedding = torch.cat([z_11, z_21, z_12, z_22], dim=1)
            
#             # Project to final embedding dimension
#             fused_embedding = self.fusion_projection(disentangled_embedding)
        
#         # 计算总融合损失
#         total_fusion_loss = fusion_losses_dict.get('disentanglement_loss', torch.tensor(0.0, device=device))
#         fusion_losses_dict['total'] = 7 * total_fusion_loss
        
#         return {
#             "fused_embedding": fused_embedding,
#             "loss_dict": fusion_losses_dict
#         }

class DistanceCorrelationLoss(nn.Module):
    """ Distance correlation loss extended for N modalities """
    def __init__(self, weight_D1=0.5, weight_D2=0.5, epsilon=1e-8):
        super().__init__()
        self.weight_D1 = weight_D1
        self.weight_D2 = weight_D2
        self.epsilon = epsilon
    
    def compute_dist_corr(self, x, y):
        a = torch.cdist(x, x, p=2)
        b = torch.cdist(y, y, p=2)

        A = a - a.mean(dim=0, keepdim=True) - a.mean(dim=1, keepdim=True) + a.mean()
        B = b - b.mean(dim=0, keepdim=True) - b.mean(dim=1, keepdim=True) + b.mean()

        # FIX: 在执行 .sqrt() 之前使用 clamp 限制最小值，防止出现 NaN 梯度
        dcov = torch.sqrt(torch.clamp((A * B).mean(), min=self.epsilon))
        dvar_x = torch.sqrt(torch.clamp((A * A).mean(), min=self.epsilon))
        dvar_y = torch.sqrt(torch.clamp((B * B).mean(), min=self.epsilon))

        dcor = dcov / torch.sqrt(dvar_x * dvar_y + self.epsilon) 
        return dcor

    def __call__(self, self_reprs: List[torch.Tensor], cross_reprs: List[torch.Tensor]):
        """ 
        Args:
            self_reprs: List of modality-specific representations (z_ii)
            cross_reprs: List of modality-shared representations (z_ij for i!=j)
        """ 
        device = self_reprs[0].device if self_reprs else 'cpu'
        
        if len(self_reprs) < 2:
            zero_loss = torch.tensor(0.0, device=device)
            return zero_loss, {'disentanglement_loss': zero_loss, 'disentanglement_D1_loss': zero_loss, 'disentanglement_D2_loss': zero_loss}

        # 1. D2 Disentanglement (Specific vs Shared)
        single_concat = torch.cat(self_reprs, dim=1)
        shared_concat = torch.cat(cross_reprs, dim=1) if len(cross_reprs) > 0 else None
        
        if shared_concat is not None:
            dcor_D2 = self.compute_dist_corr(shared_concat, single_concat)
        else:
            dcor_D2 = torch.tensor(0.0, device=device)

        # 2. D1 Disentanglement (Specific vs Specific - pairwise average)
        dcor_D1 = torch.tensor(0.0, device=device)
        count = 0
        for i in range(len(self_reprs)):
            for j in range(i + 1, len(self_reprs)):
                dcor_D1 += self.compute_dist_corr(self_reprs[i], self_reprs[j])
                count += 1
        
        if count > 0:
            dcor_D1 = dcor_D1 / count

        dcor_total = self.weight_D2 * dcor_D2 + self.weight_D1 * dcor_D1
        return dcor_total, {'disentanglement_loss': dcor_total, 'disentanglement_D1_loss': dcor_D1, 'disentanglement_D2_loss': dcor_D2}


class DIMAFFusionModule(nn.Module):
    """
    Generalized DIMAF module supporting N modalities dynamically.
    """
    def __init__(self, args, embed_dim: int = 512, max_modalities: int = 4) -> None:
        super().__init__()
        
        self.args = args
        self.embed_dim = embed_dim
        self.num_modalities = max_modalities # 支持的最大模态数
        
        self.append_dim = 32
        self.single_out_dim = embed_dim
        self.path_proj_dim_new = self.single_out_dim + self.append_dim
        
        # 扩展的模态特征嵌入： (1, N, 32)
        self.modality_embeddings = nn.Parameter(
            torch.randn(1, self.num_modalities, self.append_dim), 
            requires_grad=True
        )
        
        self.multi_out_dim = self.single_out_dim // 2

        # 动态创建 N x N 个注意力模块
        self.attention_blocks = nn.ModuleDict()
        for i in range(self.num_modalities):
            for j in range(self.num_modalities):
                # i == j 是自注意力, i != j 是交叉注意力
                self.attention_blocks[f"attn_{i}_to_{j}"] = CrossAttentionLayer(
                        dim=self.path_proj_dim_new,
                        dim_head=self.multi_out_dim,
                        heads=1)
    
        self.layer_norm = nn.LayerNorm(self.multi_out_dim)

        # 融合投影层维度: N^2 * multi_out_dim
        out_classifier_dim = (self.num_modalities ** 2) * self.multi_out_dim
        self.fusion_projection = nn.Linear(out_classifier_dim, self.embed_dim)
        
        self.dist_corr_loss = DistanceCorrelationLoss(weight_D1=0.5, weight_D2=0.5)
        print(f"DIMAFFusionModule (N={self.num_modalities}) Params: {sum(p.numel() for p in self.parameters()) / 1e6:.2f}M")

    def forward(self, embeddings: List[torch.Tensor], masks: List[Optional[torch.Tensor]]) -> Dict:
        # 获取 Batch size 和 Device
        batch_size, device = None, 'cpu'
        for e in embeddings:
            if e is not None:
                batch_size = e.size(0)
                device = e.device
                break
                
        if batch_size is None:
            raise ValueError("All embeddings cannot be None")

        # 补齐列表长度至 max_modalities
        padded_embeddings = embeddings + [None] * (self.num_modalities - len(embeddings))
        padded_masks = masks + [None] * (self.num_modalities - len(masks))
        
        # 1. 拼接模态的专属 Prompt Embedding
        enhanced_embeddings = [None] * self.num_modalities
        for i, emb in enumerate(padded_embeddings):
            if emb is not None:
                mod_emb = self.modality_embeddings[:, i:i+1, :].expand(batch_size, emb.size(1), -1)
                enhanced_embeddings[i] = torch.cat([emb, mod_emb], dim=-1)

        # 2. 执行所有的注意力操作 (N x N)
        z_outputs_dict = {}
        for i in range(self.num_modalities):
            for j in range(self.num_modalities):
                emb_i = enhanced_embeddings[i]
                emb_j = enhanced_embeddings[j]
                mask_i = padded_masks[i]
                mask_j = padded_masks[j] # FIX: 提取模态 j 的 mask
                
                if emb_i is not None and emb_j is not None:
                    # FIX: 将 mask_j 传入注意力模块
                    zp_ij = self.attention_blocks[f"attn_{i}_to_{j}"](emb_i, emb_j, mask_y=mask_j)
                    zp_ij = self.layer_norm(zp_ij)
                    z_ij = masked_mean_pool(zp_ij, mask_i)
                    z_outputs_dict[(i, j)] = z_ij
                else:
                    z_outputs_dict[(i, j)] = torch.zeros(batch_size, self.multi_out_dim, device=device)
                    
                # # 如果参与注意力的两个模态都存在，则计算
                # if emb_i is not None and emb_j is not None:
                #     zp_ij = self.attention_blocks[f"attn_{i}_to_{j}"](emb_i, emb_j)
                #     zp_ij = self.layer_norm(zp_ij)
                #     # Q 来源于模态 i，所以序列长度和模态 i 一致，使用 mask_i
                #     z_ij = masked_mean_pool(zp_ij, mask_i)
                #     z_outputs_dict[(i, j)] = z_ij
                # else:
                #     # 如果任何一个模态缺失，生成零张量，以保证最后拼接维度正确
                #     z_outputs_dict[(i, j)] = torch.zeros(batch_size, self.multi_out_dim, device=device)

        # 3. 计算多模态解耦损失 (仅统计真实存在的模态)
        present_indices = [i for i, e in enumerate(padded_embeddings) if e is not None]
        self_reprs = [z_outputs_dict[(i, i)] for i in present_indices]
        cross_reprs = [z_outputs_dict[(i, j)] for i in present_indices for j in present_indices if i != j]
        
        dist_corr_loss, loss_components = self.dist_corr_loss(self_reprs, cross_reprs)
        
        fusion_losses_dict = loss_components
        fusion_losses_dict['total'] = 7 * dist_corr_loss  # 保留你原来的乘 7 逻辑

        # 4. 拼接所有 N^2 个特征进行最终融合
        all_z = []
        for i in range(self.num_modalities):
            for j in range(self.num_modalities):
                all_z.append(z_outputs_dict[(i, j)])
                
        disentangled_embedding = torch.cat(all_z, dim=1)
        fused_embedding = self.fusion_projection(disentangled_embedding)

        return {
            "fused_embedding": fused_embedding,
            "loss_dict": fusion_losses_dict
        }

def main():
    # 1. 初始化参数
    batch_size = 2
    embed_dim = 512
    max_modalities = 5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 实例化模型
    print(f"Initializing DIMAF Fusion Module with {max_modalities} modalities...")
    model = DIMAFFusionModule(args=None, embed_dim=embed_dim, max_modalities=max_modalities).to(device)
    
    # 2. 构造模拟数据 (3个模态，每个模态的序列长度N不同)
    # Modality 0 (例如 WSI): 序列长度 100
    # Modality 1 (例如 RNA): 序列长度 50
    # Modality 2 (例如 Clinical/Graph): 序列长度 20
    emb0 = torch.randn(batch_size, 100, embed_dim).to(device)
    emb1 = torch.randn(batch_size, 50, embed_dim).to(device)
    emb2 = torch.randn(batch_size, 20, embed_dim).to(device)
    emb3 = torch.randn(batch_size, 10, embed_dim).to(device)
    
    # 构造对应的 Mask (1表示有效，0表示填充)
    mask0 = torch.ones(batch_size, 100).to(device)
    mask1 = torch.ones(batch_size, 50).to(device)
    mask2 = torch.ones(batch_size, 20).to(device)
    mask3 = torch.ones(batch_size, 10).to(device)
    
    # 测试 Case 1: 完整的三模态融合
    print("\n--- Test Case 1: Full 3-Modality Fusion ---")
    embeddings_full = [emb0, emb1, emb2, emb3]
    masks_full = [mask0, mask1, mask2, mask3]
    
    out_full = model(embeddings_full, masks_full)
    print(f"Fused Embedding Shape: {out_full['fused_embedding'].shape} (Expected: {batch_size}, {embed_dim})")
    print(f"Total Disentanglement Loss: {out_full['loss_dict']['total'].item():.4f}")
    
    # 测试 Case 2: 模态缺失 (例如病人缺少 RNA 数据，emb1传入 None)
    print("\n--- Test Case 2: Missing Modality (Input 1 is None) ---")
    embeddings_missing = [emb0, None, emb2, emb3]
    masks_missing = [mask0, None, mask2, mask3]
    
    out_missing = model(embeddings_missing, masks_missing)
    print(f"Fused Embedding Shape: {out_missing['fused_embedding'].shape} (Expected: {batch_size}, {embed_dim})")
    print(f"Total Disentanglement Loss: {out_missing['loss_dict']['total'].item():.4f}")
    print("Test passed: Missing modality handled successfully via zero-padding!")

if __name__ == "__main__":
    main()