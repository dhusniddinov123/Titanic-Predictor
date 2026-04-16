# 🚢 Titanic Survival Predictor (Classification)

A Machine Learning project focused on binary classification to predict passenger survival on the Titanic. This project explores the transition from simple decision logic to optimized **Random Forest** ensembles.

## 🚀 Key Features
- **Data Pre-processing:** Handled missing values (imputation via median) and categorical encoding (Sex mapping).
- **Feature Selection:** Filtered high-cardinality features (Tickets, Names) to focus on high-signal data (Age, Fare, Sex, Class).
- **Hyperparameter Optimization:** Utilized `GridSearchCV` to find the optimal balance of tree depth and estimator count, preventing overfitting.
- **Robust Evaluation:** Evaluated performance using Precision, Recall, and F1-Score to ensure high-quality predictions for both survivors and victims.

## 🛠️ Technology Stack
- **Python**
- **Pandas:** For data wrangling.
- **Scikit-Learn:** For modeling (Random Forest) and evaluation metrics.

## 📈 Results
- **Final Accuracy:** ~82.7%
- **Best CV Score:** ~83.9%
- **Insight:** Gender was the strongest predictor of survival, followed by ticket fare and passenger class.

## 📂 Project Structure
- `main.py`: The complete automated cleaning and modeling pipeline.
- `README.md`: Documentation of findings and methodology.

---
*Developed as part of my **ML Internship Journey**. This project demonstrates proficiency in classification algorithms and model tuning.*