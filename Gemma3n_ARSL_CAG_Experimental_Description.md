# Experimental Description: Fine-tuning Gemma-3n for Arabic Sign Language Image Captioning with Cache-Augmented Generation

## Abstract

This experimental study investigates the application of fine-tuned Gemma-3n vision-language model for Arabic Sign Language (ARSL) image captioning, enhanced with Cache-Augmented Generation (CAG) technique. The research aims to improve caption quality, inference efficiency, and contextual consistency for Arabic sign language gesture recognition and description tasks.

---

## 1. Introduction

### 1.1 Motivation

Arabic Sign Language (ARSL) presents unique challenges for automated image captioning due to:
- Limited availability of large-scale annotated datasets
- Complex gesture semantics requiring cultural and linguistic context
- Need for real-time inference in assistive technology applications
- Requirement for accurate Arabic language generation

### 1.2 Research Objectives

1. Fine-tune Gemma-3n model on ARSL dataset for specialized sign language captioning
2. Implement Cache-Augmented Generation to improve inference efficiency and consistency
3. Evaluate model performance using standard image captioning metrics
4. Compare results with baseline VLM models (BLIP2, Florence-2, LLaVA, etc.)

### 1.3 Contributions

- First application of Gemma-3n for Arabic sign language image captioning
- Novel integration of CAG technique for sign language domain
- Comprehensive evaluation on ARSL dataset
- Open-source implementation for reproducibility

---

## 2. Dataset Description

### 2.1 ARSL Dataset

**Dataset Name:** Arabic Sign Language (ARSL) Image Dataset

**Characteristics:**
- **Size:** 1000 images (as referenced in project README)
- **Format:** JPG images
- **Content:** Arabic sign language gestures and signs
- **Annotations:** Arabic text captions describing the signs
- **Language:** Arabic (Modern Standard Arabic and/or dialectal variations)

### 2.2 Data Preprocessing

**Image Preprocessing:**
- Resize images to model input size (e.g., 224×224 or 384×384)
- Normalize pixel values using ImageNet statistics
- Apply data augmentation (rotation, brightness, contrast) during training

**Text Preprocessing:**
- Tokenization using Gemma tokenizer with Arabic support
- Maximum sequence length: 128 tokens
- Special tokens: `<bos>`, `<eos>`, `<pad>`
- Handle Arabic diacritics and normalization

### 2.3 Data Split

- **Training Set:** 70% (700 images)
- **Validation Set:** 15% (150 images)
- **Test Set:** 15% (150 images)

Stratified split to ensure balanced representation of sign categories.

---

## 3. Model Architecture

### 3.1 Gemma-3n Overview

**Model:** Gemma-3n (Gemma 3 Nano)
- **Type:** Vision-Language Model (VLM)
- **Vision Encoder:** SigLIP or similar vision transformer
- **Language Model:** Gemma-2B or Gemma-3B decoder
- **Parameters:** ~2-3 billion parameters
- **Context Length:** Up to 8192 tokens
- **Multimodal Fusion:** Cross-attention mechanism

### 3.2 Model Components

```
Input Image → Vision Encoder → Visual Embeddings
                                      ↓
                              Cross-Attention Layer
                                      ↓
Text Prompt → Tokenizer → Text Embeddings → Language Decoder → Caption
```

**Vision Encoder:**
- Processes input images into visual token embeddings
- Typically 256-576 visual tokens per image
- Frozen or fine-tuned depending on strategy

**Language Decoder:**
- Gemma-based autoregressive decoder
- Generates Arabic text tokens
- Supports bidirectional attention for visual tokens

---

## 4. Fine-tuning Methodology

### 4.1 Fine-tuning Strategy

**Approach:** Parameter-Efficient Fine-Tuning (PEFT) using LoRA

**LoRA Configuration:**
- **Rank (r):** 16-32
- **Alpha:** 32-64
- **Target Modules:** Query and Value projection layers
- **Dropout:** 0.05
- **Trainable Parameters:** ~1-2% of total parameters

**Alternative:** Full fine-tuning if computational resources permit

### 4.2 Training Configuration

**Hyperparameters:**
```yaml
Optimizer: AdamW
Learning Rate: 2e-5 (with warmup)
Warmup Steps: 100
Batch Size: 8 (with gradient accumulation)
Gradient Accumulation Steps: 4
Effective Batch Size: 32
Epochs: 10-20
Weight Decay: 0.01
Learning Rate Schedule: Cosine annealing
Mixed Precision: bfloat16
Gradient Clipping: 1.0
```

**Loss Function:**
- Cross-entropy loss on caption tokens
- Ignore padding tokens in loss calculation

**Regularization:**
- Dropout: 0.1
- Label smoothing: 0.1
- Early stopping: Patience of 3 epochs

### 4.3 Training Procedure

1. **Initialization:** Load pre-trained Gemma-3n weights
2. **LoRA Injection:** Add LoRA adapters to target layers
3. **Freeze Base Model:** Keep pre-trained weights frozen
4. **Train LoRA:** Update only LoRA parameters
5. **Validation:** Evaluate on validation set every epoch
6. **Checkpoint:** Save best model based on validation loss

---

## 5. Cache-Augmented Generation (CAG)

### 5.1 CAG Motivation

**Challenges in Standard Generation:**
- Redundant computation of visual embeddings for each token
- Inconsistent caption generation across similar images
- High latency for real-time applications

**CAG Benefits:**
- Reduced inference time (30-50% speedup)
- Improved consistency through cached context
- Lower memory footprint during generation

### 5.2 CAG Architecture

**Key-Value Cache Structure:**
```python
cache = {
    'visual_keys': Tensor[batch, num_visual_tokens, hidden_dim],
    'visual_values': Tensor[batch, num_visual_tokens, hidden_dim],
    'text_keys': Tensor[batch, seq_len, hidden_dim],
    'text_values': Tensor[batch, seq_len, hidden_dim]
}
```

**Cache Components:**

1. **Visual Cache:**
   - Store visual token embeddings from vision encoder
   - Reuse across all decoding steps
   - No recomputation needed

2. **Text Cache (KV Cache):**
   - Store key-value pairs from previous tokens
   - Incrementally updated during generation
   - Standard autoregressive caching

3. **Cross-Attention Cache:**
   - Cache cross-attention weights between visual and text tokens
   - Reuse for similar sign patterns

### 5.3 CAG Implementation

**Algorithm:**

```
1. Encode image → visual_embeddings
2. Cache visual_embeddings (static throughout generation)
3. Initialize text_cache = []
4. For each generation step t:
   a. Retrieve cached visual_embeddings
   b. Retrieve cached text_keys, text_values (for tokens < t)
   c. Compute attention only for new token t
   d. Update text_cache with new key-value pairs
   e. Generate next token
5. Return complete caption
```

**Cache Management:**
- **Cache Size:** Limited by max sequence length
- **Cache Eviction:** FIFO for long sequences
- **Cache Sharing:** Batch-level caching for similar images

### 5.4 CAG Optimization Techniques

1. **Static Visual Cache:** Visual embeddings computed once per image
2. **Incremental KV Cache:** Only compute attention for new tokens
3. **Flash Attention:** Use optimized attention kernels
4. **Quantization:** INT8 quantization for cache storage
5. **Prefix Caching:** Cache common prompt prefixes

---

## 6. Experimental Setup

### 6.1 Hardware Configuration

**Training:**
- GPU: NVIDIA A100 (40GB) or V100 (32GB)
- CPU: 16+ cores
- RAM: 64GB+
- Storage: 500GB SSD

**Inference:**
- GPU: NVIDIA T4 or RTX 3090
- CPU: 8+ cores
- RAM: 32GB

### 6.2 Software Environment

```yaml
Python: 3.10+
PyTorch: 2.1.0+
Transformers: 4.36.0+
PEFT: 0.7.0+
Accelerate: 0.25.0+
BitsAndBytes: 0.41.0+ (for quantization)
Pillow: 10.0.0+
Datasets: 2.14.0+
```

### 6.3 Baseline Models

Compare Gemma-3n+CAG against:
1. BLIP2 (Salesforce)
2. Florence-2 (Microsoft)
3. LLaVA (various versions)
4. InternVL
5. PaliGemma-2
6. MolmoE-1B
7. Moondream

---

## 7. Evaluation Metrics

### 7.1 Caption Quality Metrics

**1. BLEU (Bilingual Evaluation Understudy)**
- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- Measures n-gram overlap with reference captions
- Range: 0-1 (higher is better)

**2. METEOR (Metric for Evaluation of Translation with Explicit ORdering)**
- Considers synonyms and stemming
- Better for Arabic morphology
- Range: 0-1 (higher is better)

**3. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)**
- Longest common subsequence
- Measures fluency and coherence
- Range: 0-1 (higher is better)

**4. CIDEr (Consensus-based Image Description Evaluation)**
- TF-IDF weighted n-gram matching
- Standard for image captioning
- Range: 0-10+ (higher is better)

**5. SPICE (Semantic Propositional Image Caption Evaluation)**
- Semantic graph matching
- Evaluates object, attribute, and relation accuracy
- Range: 0-1 (higher is better)

**6. CLIPScore**
- Vision-language similarity using CLIP
- Measures semantic alignment
- Range: 0-1 (higher is better)

### 7.2 Arabic-Specific Metrics

**1. Arabic BLEU (AraBLEU)**
- Adapted for Arabic morphology
- Handles diacritics and normalization

**2. Character-level Metrics**
- Character Error Rate (CER)
- Accounts for Arabic script variations

**3. Semantic Similarity**
- Arabic BERT embeddings (AraBERT)
- Cosine similarity between embeddings

### 7.3 Efficiency Metrics

**1. Inference Time**
- Time per image (milliseconds)
- Tokens per second

**2. Memory Usage**
- Peak GPU memory (GB)
- Cache memory overhead

**3. Throughput**
- Images per second
- Batch processing efficiency

**4. CAG Speedup**
- Speedup ratio: (baseline_time / CAG_time)
- Cache hit rate

### 7.4 Diversity Metrics

**1. Perplexity**
- Language model perplexity
- Lower indicates better fluency

**2. Distinct-N**
- Ratio of unique n-grams
- Measures caption diversity

**3. Self-BLEU**
- BLEU between generated captions
- Lower indicates more diversity

---

## 8. Experimental Procedure

### 8.1 Phase 1: Baseline Evaluation

1. Load pre-trained Gemma-3n model
2. Evaluate on ARSL test set (zero-shot)
3. Record baseline metrics
4. Analyze failure cases

### 8.2 Phase 2: Fine-tuning

1. Prepare ARSL training data
2. Configure LoRA adapters
3. Train model for 10-20 epochs
4. Monitor validation metrics
5. Select best checkpoint
6. Evaluate on test set

### 8.3 Phase 3: CAG Integration

1. Implement CAG mechanism
2. Integrate with fine-tuned model
3. Optimize cache parameters
4. Measure inference speedup
5. Evaluate caption quality with CAG

### 8.4 Phase 4: Ablation Studies

**Ablation Experiments:**

1. **LoRA Rank:** Test r ∈ {8, 16, 32, 64}
2. **Learning Rate:** Test lr ∈ {1e-5, 2e-5, 5e-5}
3. **Cache Size:** Test cache_size ∈ {128, 256, 512}
4. **Fine-tuning Strategy:** Compare LoRA vs. full fine-tuning
5. **Vision Encoder:** Frozen vs. fine-tuned

### 8.5 Phase 5: Comparative Analysis

1. Compare with baseline VLMs
2. Statistical significance testing (t-test, Wilcoxon)
3. Qualitative analysis of generated captions
4. Error analysis and categorization

---

## 9. Expected Results

### 9.1 Performance Expectations

**Caption Quality:**
- BLEU-4: 0.25-0.35 (improvement over baseline)
- CIDEr: 0.8-1.2
- CLIPScore: 0.70-0.80
- METEOR: 0.30-0.40

**Efficiency Gains:**
- Inference speedup: 30-50% with CAG
- Memory reduction: 20-30%
- Throughput increase: 40-60%

### 9.2 Hypotheses

**H1:** Fine-tuned Gemma-3n will outperform zero-shot baseline on ARSL dataset
**H2:** CAG will reduce inference time without significant quality degradation
**H3:** LoRA fine-tuning will achieve comparable results to full fine-tuning
**H4:** Model will generalize to unseen sign variations

---

## 10. Limitations and Future Work

### 10.1 Limitations

1. **Dataset Size:** 1000 images may limit generalization
2. **Arabic Dialects:** Model may favor MSA over dialects
3. **Gesture Complexity:** Complex multi-hand signs may be challenging
4. **Real-time Constraints:** CAG may still not meet strict real-time requirements

### 10.2 Future Directions

1. **Data Augmentation:** Expand dataset with synthetic data
2. **Multi-modal Fusion:** Incorporate video sequences
3. **Cross-lingual Transfer:** Leverage other sign language datasets
4. **Deployment:** Optimize for mobile and edge devices
5. **User Studies:** Evaluate with deaf community feedback

---

## 11. Reproducibility

### 11.1 Code Availability

- Implementation notebook: `Gemma3n_ARSL_CAG_finetuning.ipynb`
- Configuration file: `gemma3n_cag_config.yaml`
- Evaluation scripts: `evaluation/` directory
- Model checkpoints: Available upon request

### 11.2 Random Seeds

- PyTorch seed: 42
- NumPy seed: 42
- Python random seed: 42
- CUDA deterministic: True

### 11.3 Documentation

- Detailed training logs
- Hyperparameter configurations
- Model architecture diagrams
- Sample outputs and visualizations

---

## 12. Ethical Considerations

### 12.1 Dataset Ethics

- Ensure proper consent for sign language images
- Respect privacy of individuals in images
- Acknowledge cultural sensitivity of ARSL

### 12.2 Model Bias

- Monitor for gender, age, and cultural biases
- Evaluate fairness across different sign categories
- Ensure inclusive representation

### 12.3 Accessibility

- Develop model for assistive technology
- Collaborate with deaf community
- Ensure practical utility and usability

---

## 13. References

### 13.1 Model References

1. Gemma Team. (2024). "Gemma: Open Models Based on Gemini Research and Technology"
2. Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models"
3. Li, J., et al. (2023). "BLIP-2: Bootstrapping Language-Image Pre-training"

### 13.2 Dataset References

1. ARSL Dataset documentation
2. Arabic Sign Language linguistic resources
3. Sign language recognition literature

### 13.3 Evaluation References

1. Papineni, K., et al. (2002). "BLEU: a Method for Automatic Evaluation"
2. Vedantam, R., et al. (2015). "CIDEr: Consensus-based Image Description Evaluation"
3. Hessel, J., et al. (2021). "CLIPScore: A Reference-free Evaluation Metric"

---

## 14. Appendix

### 14.1 Hyperparameter Grid

| Parameter | Values Tested |
|-----------|---------------|
| Learning Rate | 1e-5, 2e-5, 5e-5 |
| LoRA Rank | 8, 16, 32, 64 |
| LoRA Alpha | 16, 32, 64 |
| Batch Size | 4, 8, 16 |
| Epochs | 10, 15, 20 |
| Warmup Steps | 50, 100, 200 |

### 14.2 Sample Outputs

```
Image: [Arabic sign for "hello"]
Reference: مرحبا، تحية باليد اليمنى
Generated: مرحبا، إشارة تحية باليد
BLEU-4: 0.42
```

### 14.3 Error Categories

1. **Gesture Misidentification:** Wrong sign recognized
2. **Incomplete Description:** Missing gesture details
3. **Arabic Grammar Errors:** Incorrect morphology
4. **Context Errors:** Wrong semantic interpretation

---

## Contact Information

**Researcher:** [Your Name]
**Institution:** [Your Institution]
**Email:** [Your Email]
**Project Repository:** [GitHub Link]

---

**Document Version:** 1.0
**Last Updated:** November 10, 2025
**Status:** Experimental Protocol
