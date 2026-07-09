# 🚀 LoRA Fine-Tuning of Qwen2.5-0.5B-Instruct for Customer Support

A complete end-to-end Large Language Model (LLM) fine-tuning project using **LoRA (Low-Rank Adaptation)** and **QLoRA-style parameter-efficient training** to build an intelligent customer support assistant for **TechNova Electronics**.

The project demonstrates the complete workflow—from dataset creation and preprocessing to model fine-tuning, evaluation, and inference—using Google Colab.

---

## 📌 Project Overview

Customer support is one of the most practical applications of Large Language Models. Instead of training an LLM from scratch, this project fine-tunes an instruction-following model on a custom customer support dataset using **LoRA**, allowing the model to answer company-specific questions while training only a small fraction of the model parameters.

The assistant is trained to answer questions related to:

* 📦 Shipping & Delivery
* 🔄 Returns & Refunds
* 🛡️ Warranty Policies
* 💳 Payment Methods
* 📍 Order Tracking
* ❌ Order Cancellation
* 🌍 International Shipping
* 👤 Customer Support Policies

---

# 🧠 Model Information

| Item                 | Value                 |
| -------------------- | --------------------- |
| Base Model           | Qwen2.5-0.5B-Instruct |
| Fine-Tuning Method   | LoRA                  |
| Framework            | Transformers + TRL    |
| PEFT Library         | PEFT                  |
| Training Environment | Google Colab          |
| Language             | Python                |

---

# 📂 Repository Structure

```text
.
├── data
│   ├── raw
│   │   ├── company_policies.json
│   │   ├── question_templates.json
│   │   └── answer_templates.json
│   │
│   └── processed
│       └── dataset.json
│
├── notebooks
│   └── LoRA_Fine_Tuning_Qwen2.5_TechNova.ipynb
│
├── outputs
│   ├── lora_adapter
│   └── evaluation_results.json
│
├── README.md
├── requirements.txt
└── LICENSE
```

---

# 📊 Dataset

The dataset was created specifically for this project.

### Raw Data

The raw knowledge base consists of:

* Company policies
* Question templates
* Answer templates

These were combined to generate a synthetic instruction-following dataset for supervised fine-tuning.

Each training example follows the format:

```json
{
    "instruction": "Answer the customer's question accurately using TechNova Electronics policies.",
    "input": "How long does shipping take?",
    "output": "Standard delivery windows range around 3–5 business days from order confirmation."
}
```

---

# ⚙️ Fine-Tuning Pipeline

The complete workflow consists of:

1. Load the custom dataset
2. Split into training and validation sets
3. Convert examples into chat format
4. Apply the Qwen chat template
5. Configure LoRA
6. Fine-tune using TRL's `SFTTrainer`
7. Evaluate the model
8. Save the LoRA adapter
9. Perform inference

---

# 🔧 LoRA Configuration

```python
r = 16
lora_alpha = 32
lora_dropout = 0.05
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj"
]
```

---

# 📈 Training Configuration

| Parameter             | Value |
| --------------------- | ----: |
| Epochs                |     3 |
| Batch Size            |     2 |
| Gradient Accumulation |     4 |
| Learning Rate         |  2e-4 |
| Max Sequence Length   |   512 |
| Optimizer             | AdamW |
| Mixed Precision       |  FP16 |

---

# 📊 Evaluation Results

| Metric              |       Value |
| ------------------- | ----------: |
| Training Loss       |  **0.1400** |
| Validation Loss     |  **0.1538** |
| Mean Token Accuracy |  **95.21%** |
| Entropy             |  **0.1942** |
| Training Tokens     | **160,821** |

The validation loss remained close to the training loss, indicating that the fine-tuned model generalized well to unseen validation examples with no obvious signs of overfitting.

---

# 💬 Example Inference

### Question

```
How long does shipping take?
```

### Model Response

```
Standard delivery windows range around 3–5 business days from order confirmation.
```

---

# 🛠️ Technologies Used

* Python
* Google Colab
* PyTorch
* Hugging Face Transformers
* TRL
* PEFT
* Datasets
* Accelerate
* BitsAndBytes

---

# ▶️ Running the Project

### Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Open the notebook

Launch the notebook in Google Colab or Jupyter Notebook and execute the cells in order.

---

# 📌 Future Improvements

* Train on a larger and more diverse customer support dataset.
* Compare LoRA with full fine-tuning.
* Experiment with larger instruction-tuned models.
* Integrate Retrieval-Augmented Generation (RAG) for dynamic knowledge retrieval.
* Deploy the assistant as a web application or API.

---

# 👨‍💻 Author

**Sami-ur-Rehman**

If you found this project helpful or interesting, feel free to ⭐ the repository and connect with me on LinkedIn.

---

# 📜 License

This project is released under the MIT License.
