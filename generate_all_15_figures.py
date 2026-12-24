from experiments.run_all_experiments import run
if __name__ == "__main__":
    result = run()
    print("Regenerated 16 enhanced, publication-style quantum figures.")
    print("Selected route:", result["selected_route_nodes"])
