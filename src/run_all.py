"""Run every step after the download, in the right order.

Outputs : all tables in outputs/results and all plots in outputs/plots
Note    : every result then belongs to the same satellite and the same data
"""
import check_target
import collision_risk
import deltav_budget
import propagation
import screening
import shortlist

STEPS = [("Check the target satellite", check_target), ("Task 1: choose 25 objects", shortlist),
         ("Task 1: follow the orbits", propagation), ("Task 2: find close passes", screening),
         ("Task 3: collision risk and maneuver", collision_risk), ("Task 4: propellant for 5 years", deltav_budget)]

if __name__ == "__main__":
    for title, step in STEPS:
        print(f"\n===== {title} =====")
        step.main()
