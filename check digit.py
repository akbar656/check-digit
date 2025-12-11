from sklearn.datasets import fetch_openml

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split

from sklearn import metrics

import matplotlib.pyplot as plt

## load Mnist dataset from openml (you can also use sklearn inbuilt datasets)

mnist = fetch_openml('mnist_784', version=1)

##data preprocessing 
x = mnist ['data'] / 255.0 #normalize the data (pixels between 0 and 1)
y = mnist ['target'].astype(int) #label (0-9)

##split into training and test sets
X_train, X_test, y_train, y_train - train_test_split(X, y, test_size=0.2, random_state=42)

# create and train logistic regression model

model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

#evaluate the model
y_pred = model.predict(X_test)
accuracy = metrics.accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy}")

for i in range(5):
    plt.image(X_test.iloc[1].value.reshape(28,28), cmap=plt.cm.binary)
    plt.title(f"Predicted: {y_pred[1]}, Actual {y_test.iloc[i]}")
    plt.show()