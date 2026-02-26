# Jujutsu Kaisen Domain Expansion AI Web App

An AI-powered interactive web application inspired by **Jujutsu Kaisen**, where hand gestures trigger anime domain expansions in real time.

This project combines computer vision, machine learning, and web development to create a cinematic, anime-style experience using your webcam.

Built purely out of passion and curiosity for AI + anime.

---

## Project Idea

The system detects hand gestures through the webcam and predicts which "Domain Expansion" pose is being performed.

When a domain is detected:

- cinematic UI activates
- domain name appears
- anime-style sound plays
- visual effects trigger
- live camera feed continues

This creates an interactive "anime simulation" experience in the browser.

---

## AI Model

- MediaPipe Hands for landmark detection
- Custom dataset created manually
- TensorFlow Lite model for gesture classification
- Feature scaling using saved scaler

### Dataset note

This is a **small-scale, self-collected dataset** made for experimentation and learning.

- Recorded manually using webcam
- Limited samples per gesture
- Not production-level accuracy
- Built for fun, research practice, and passion

---

## Supported Domains

- Limitless Void (Gojo)
- Malevolent Shrine (Sukuna)
- Chimera Shadow Garden (Megumi)
- Neutral state

---

## Tech Stack

### AI
- Python
- MediaPipe
- TensorFlow Lite
- NumPy
- Scikit-learn

### Backend
- Flask
- OpenCV

### Frontend
- HTML
- CSS
- JavaScript
- Real-time camera stream
- Animation effects
- Sound triggers

---

## Project Structure
