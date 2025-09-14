import tkinter as tk
from tkinter import messagebox
import joblib
import re
import string

# Load saved model and vectorizer
try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
    messagebox.showerror("Error", "Model or vectorizer file not found! Run the training script first.")
    exit()

# Cleaning function (same as in training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = re.sub(f"[{string.punctuation}]", "", text)  # Remove punctuation
    return text

# Spam check function
def check_spam():
    message = text_box.get("1.0", tk.END).strip()
    if message == "":
        messagebox.showwarning("Warning", "Please enter a message!")
        return
    
    cleaned_message = clean_text(message)
    vectorized_message = vectorizer.transform([cleaned_message])
    prediction = model.predict(vectorized_message)[0]
    
    if prediction == 1:
        result_label.config(text="🚨 Spam Message", fg="red")
    else:
        result_label.config(text="✅ Not Spam", fg="green")

# Create window
root = tk.Tk()
root.title("Spam Detector")
root.geometry("500x400")
root.resizable(False, False)

# Heading
heading = tk.Label(root, text="📩 Spam Detector", font=("Arial", 18, "bold"))
heading.pack(pady=15)

# Input box
text_box = tk.Text(root, height=6, width=50, font=("Arial", 12))
text_box.pack(pady=10)

# Button
check_button = tk.Button(root, text="Check Message", font=("Arial", 12), bg="blue", fg="white", command=check_spam)
check_button.pack(pady=5)

# Result label
result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=15)

# Run
root.mainloop()
