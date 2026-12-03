
import mlflow

# Connect to MLflow tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("RodentSense_AI")

# Actual validation results from SAS Viya
models = [
    {
        "name": "Logistic Regression",
        "accuracy": 0.7832,
        "auc": 0.7686,
        "ks": 0.4228,
        "ase": 0.1810,
        "lift_10": 3.6819
    },
    {
        "name": "Decision Tree",
        "accuracy": 0.7908,
        "auc": 0.7526,
        "ks": 0.4229,
        "ase": 0.1894,
        "lift_10": 3.7503
    },
    {
        "name": "Forest",
        "accuracy": 0.6874,
        "auc": 0.7816,
        "ks": 0.4237,
        "ase": 0.2054,
        "lift_10": 3.7055
    },
    {
        "name": "Gradient Boosting",
        "accuracy": 0.8767,
        "auc": 0.7817,
        "ks": 0.4356,
        "ase": 0.1210,
        "lift_10": 3.7995
    },
    {
        "name": "Neural Network",
        "accuracy": 0.8057,
        "auc": 0.7688,
        "ks": 0.4298,
        "ase": 0.1908,
        "lift_10": 3.6617
    }
]

for model in models:

    with mlflow.start_run(run_name=model["name"]):

        # Model parameters
        mlflow.log_params({
            "algorithm": model["name"],
            "training_platform": "SAS Viya",
            "dataset": "NYC_RODENT_INSPECTIONS",
            "task": "Binary Classification",
            "target": "RODENT_RISK",
            "total_records": 1092785,
            "training_records": 680452,
            "validation_records": 156002,
            "testing_records": 256331,
            "partition_method": "Chronological",
            "class_weighting": True,
            "evaluation_partition": "Validation",
            "evaluation_threshold": 0.50
        })

        # Evaluation metrics
        mlflow.log_metrics({
            "validation_accuracy": model["accuracy"],
            "validation_auc": model["auc"],
            "validation_ks": model["ks"],
            "validation_ase": model["ase"],
            "validation_lift_10": model["lift_10"]
        })

        # Experiment metadata
        mlflow.set_tags({
            "project": "RodentSense AI",
            "source": "SAS Viya Model Studio",
            "tracking_type": "Imported SAS Results",
            "model_status": (
                "Champion"
                if model["name"] == "Gradient Boosting"
                else "Challenger"
            )
        })

        if model["name"] == "Gradient Boosting":
            mlflow.log_params({
                "learning_rate": 0.1,
                "configured_trees": 100,
                "actual_trees": 6,
                "maximum_depth": 4,
                "subsampling_rate": 0.5,
                "random_seed": 12345,
                "selection_metric": "Validation KS",
                "operational_threshold": 0.39
            })

        print(f"Successfully logged: {model['name']}")

print("\nAll five SAS models logged successfully!")
