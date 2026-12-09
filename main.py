"""Application entry point placeholder for future milestones.

The current milestone provides the ETL, EDA, and machine-learning modules,
which are executed independently with ``python -m scripts.etl``,
``python -m scripts.eda``, and ``python -m scripts.machine_learning``.
PostgreSQL integration and orchestration are planned for later milestones;
this file deliberately does not orchestrate them yet.
"""


def main() -> None:
    """Report the current milestone and how to run the available modules."""
    print("Predictive Maintenance & Failure Analytics System")
    print("Current milestone: ETL, exploratory data analysis, and machine learning")
    print("Run ETL with: python -m scripts.etl")
    print("Run EDA with: python -m scripts.eda")
    print("Run machine learning with: python -m scripts.machine_learning")


if __name__ == "__main__":
    main()
