# 📰 Fake News Detection System

An AI-powered Fake News Detection web application built using Python, BERT, Transformers, and Streamlit.  
This project analyzes news articles and predicts whether the content is likely to be **Real** or **Fake** using Natural Language Processing (NLP) and Deep Learning techniques.

---

## 🚀 Features

- ✅ Detects fake and real news articles
- 🤖 BERT-based NLP classification model
- 📊 Confidence score prediction
- 🌐 Interactive Streamlit web interface
- ⚡ Real-time news analysis
- 🧠 Transformer-powered text understanding

---

## 🛠️ Technologies Used

- Python
- Transformers
- PyTorch
- Streamlit
- Scikit-learn
- Pandas
- Hugging Face

---

## 📂 Project Structure

```bash
Fake-News-Detector/
│
├── dataset/
│   ├── Fake.csv
│   └── True.csv
│
├── model/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Fake-News-Detector.git
```

Move into the project directory:

```bash
cd Fake-News-Detector
```

Install required dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧠 Train the Model

Run the training script to generate the model files locally:

```bash
python train.py
```

This will automatically create the required files inside the `model/` directory.

---

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal.

---

## 📊 Dataset

Dataset used:
**Fake and Real News Dataset** from Kaggle.

The dataset contains labeled real and fake news articles used for training and evaluation.

---

## ⚠️ Important Note

The trained model files are not included in this repository due to GitHub file size limitations.

To generate the model locally, run:

```bash
python train.py
```

---

## 📌 Future Improvements

- 🔍 Live fact-checking API integration
- 🌍 Multilingual fake news detection
- 📰 News source credibility analysis
- 📈 Explainable AI predictions
- ☁️ Cloud deployment support
- 📱 Mobile responsive interface

---

## 👨‍💻 Author

**Peer Ubaidur Rahman H**

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
