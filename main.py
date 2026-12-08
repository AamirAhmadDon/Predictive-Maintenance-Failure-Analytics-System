"""Application entry point placeholder for future milestones.

The current milestone provides the ETL and EDA modules, which are executed
independently with ``python -m scripts.etl`` and ``python -m scripts.eda``.
Machine learning, PostgreSQL integration, and dashboards are planned for
later milestones; this file deliberately does not orchestrate them yet.
"""


def main() -> None:
    """Report the current milestone and how to run the available modules."""
    print("Predictive Maintenance & Failure Analytics System")
    print("Current milestone: ETL and exploratory data analysis")
    print("Run ETL with: python -m scripts.etl")
    print("Run EDA with: python -m scripts.eda")


if __name__ == "__main__":
    main()
