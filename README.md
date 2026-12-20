# leo-conjunction-analysis
Python tool for LEO conjunction assessment, collision probability estimation, and collision avoidance maneuver planning using TLE data and SGP4.

# LEO Conjunction Assessment and Collision Avoidance

A Python tool for basic conjunction assessment and collision avoidance analysis
of a representative LEO satellite, using public TLE data and SGP4 propagation.

## What it does

1. **Orbital data processing**
   Downloads TLEs for one target satellite and nearby objects, propagates them
   with SGP4 over one month and plots their trajectories.
2. **Conjunction assessment**
   Finds close approaches with the target, computes the time of closest
   approach (TCA), miss distance (total and in radial, along-track and
   cross-track components) and relative velocity, and ranks the events.
3. **Collision risk and avoidance**
   Estimates collision probability for the most critical event using assumed
   covariance, shows how orbital uncertainty affects that probability, and
   plans an avoidance manoeuvre with its delta-v and the miss distance before
   and after.
4. **Constellation-level notes**
   Outlines how the approach scales to a large constellation and estimates the
   delta-v budget for a 5-year mission.
