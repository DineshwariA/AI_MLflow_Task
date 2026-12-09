
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Set MLflow experiment
mlflow.set_experiment("Iris Classification Experiment")

# Start MLflow run
with mlflow.start_run():

    # Create model
    model = LogisticRegression(max_iter=200)

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    # Log parameters
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("max_iter", 200)
    mlflow.log_param("test_size", 0.2)

    # Log accuracy
    mlflow.log_metric("accuracy", accuracy)

    # Log trained model
    mlflow.sklearn.log_model(model, artifact_path="model")

    print("Model Training Completed!")
    print("Accuracy:", accuracy)
    print("MLflow Run ID:", mlflow.active_run().info.run_id)
