"""Use the shared process driver for the two-slot admission comparison."""
from .paired_panel import main


if __name__ == "__main__":
    main(queue=True)
