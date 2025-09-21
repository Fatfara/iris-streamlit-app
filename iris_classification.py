import pandas as pd
from sklearn.datasets import load_iris
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib


# Load iris dataset from sklearn
iris = load_iris()

# Convert to pandas DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column (species labels as numbers 0,1,2)
df['species'] = iris.target

# Preview the first 5 rows
print(df.head())
# Show basic statistics
print("\nDataset Summary:\n", df.describe())

# Count of each species
print("\nSpecies Distribution:\n", df['species'].value_counts())

# Pairplot to visualize feature relationships
sns.pairplot(df, hue="species", diag_kind="kde")
# plt.show()

# Separate features (X) and target (y)
X = df.drop('species', axis=1)
y = df['species']

# Split the dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# Create and train the model
model = LogisticRegression(max_iter=200)   # max_iter ensures convergence
model.fit(X_train, y_train)

print("\nModel training completed.")

# Predict on the test set
y_pred = model.predict(X_test)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy on test set:", accuracy)

# Detailed classification report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Example measurement: [sepal length, sepal width, petal length, petal width]
sample = [[5.1, 3.5, 1.4, 0.2]]  # You can change these numbers

# Predict the species
prediction = model.predict(sample)
print("\nPredicted species:", iris.target_names[prediction][0])

joblib.dump(model, "iris_model.pkl")
