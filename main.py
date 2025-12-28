# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
# based on the tutorial here: https://dev.to/sreeni5018/unleash-the-power-of-boosting-a-practical-guide-to-ensemble-learning-part-iii-317h

# 1) Include the needed libraries
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import ExtraTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import numpy as np
from typing import List

from fastapi import FastAPI, Depends
from pydantic import BaseModel, Field
import uvicorn


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.

def main():
    use_classif = 2  # 1 - DecisionTree, 2 - ExtraTree,
    # 2) Load the digits dataset
    digits = load_digits()
    X = digits.data
    y = digits.target

    # split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

    # display the test samples and their indices
    test_indices = np.random.choice(len(X_test), 20, replace=False)
    print("Test samples and their indices:")
    for idx in test_indices:
        print(f"Index: {idx}, Sample: {X_test[idx]}, Label: {y_test[idx]}")

    # 3) Display sample digits from the test set
    plt.figure(figsize = (15, 12))
    for i, idx, in enumerate(test_indices):
        plt.subplot(5, 4, i + 1)
        plt.imshow(X_test[idx].reshape(8, 8), cmap='gray', interpolation = 'nearest')
        plt.title(f'Digits: {y_test[idx]}', fontsize = 12, pad = 8)
        plt.axis('off')
    plt.suptitle('Sample Digits from Test Set', fontsize = 16, y = 0.95)
    plt.tight_layout()
    plt.show()



    # 4) Train the AdaBoost Classifier

    if use_classif == 2:
        # initialize the base Decision Tree classifier
        tree = DecisionTreeClassifier(max_depth=1, random_state = 42)
        # initialize the AdaBoost classifier with the base estimator
        boosting = AdaBoostClassifier(base_estimator=tree, n_estimators=100, random_state=42)

    if use_classif == 2:
        # initialize the base Extra Tree classifier
        tree = ExtraTreeClassifier(max_depth=10, random_state = 50)
        # initialize the AdaBoost classifier with the base estimator
        boosting = AdaBoostClassifier(base_estimator=tree, n_estimators=100, random_state=42)


    # train the adaboost classifier
    boosting.fit(X_train, y_train)


    # 5) Evaluate the model
    # make predictions on the test set
    y_pred = boosting.predict(X_test)

    # evaulate the model's performance
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # visualize the confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()


    # 6) Save the trained model using pickle
    with open('AdaBoost_model.pkl', 'wb') as model_file:
        pickle.dump(boosting, model_file)

    # 7 Sample prediction
    startSample = 1
    endSample = 7
    data = X_test[startSample:endSample]
    predictions = boosting.predict(data)
    print(f"Sample Predictions for first test samples:, {predictions}")
    print(f"Actual Labels for first test samples:, {y_test[startSample:endSample]}")
    print(f"Predicted Values: {y_pred[startSample:endSample]}")


    # 8) Create a FastAPI app to serve the model
    class DigitalInput(BaseModel):
        """Pydantic model for digit recognition input"""
        pixel_values: List[float] = Field(...,
                                   description="Array of 64 pixel values (8x8 image flattened)",
                                   min_items=64,
                                   max_items=64)

    # implement the fastAPI routes
    app = FastAPI(
        title="Digit Recognition API",
        description="API for recognizing handwritten digits using a trained AdaBoost model",
        version="1.0.0"
    )

    @app.get('/')
    def read_root():
        return {"message": "Welcome to the Digit Recognition API!"}

    @app.post("/predict")
    def predict(data: DigitalInput):
        """Predict the digit from input pixel values."""
        try:
            with open('boosting_model.pkl', 'rb') as model_file:
                boosting = pickle.load(model_file)

                # convert input data to correct shape
                input_data = np.array(data.pixel_values).reshape(1, -1)
                prediction = boosting.predict(input_data)
                return {
                    "predicted_digit": int(prediction[0]),
                    "confidence": "high" if max(boosting.predict_proba(input_data)[0]) > 0.8 else "low"
                }
        except Exception as e:
            return {"error": str(e)}

    #uvicorn.run("main:app", host="127.0.0.1", port=5000, reload=True)




# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

    main()
    #uvicorn.run("main:app", host="127.0.0.1", port=5000, reload=True)


# See PyCharm help at https://www.jetbrains.com/help/pycharm/
