
import json

import os

from student_agent import AssemblyAgent

from llm_engine import qwen



TASK_PATH_CANDIDATES = [

    "Task.json",

    "data/Task.json",

]



OUTPUT_PATH_CANDIDATES = [

    "submission.json",

    "outputs/submission.json",

]





def resolve_existing_path(candidates):

    for p in candidates:

        if os.path.exists(p):

            return p

    return candidates[0]





def main():

    task_path = resolve_existing_path(TASK_PATH_CANDIDATES)



    with open(task_path, "r") as f:

        tasks = json.load(f)



    agent = AssemblyAgent()

    submission = []



    for task in tasks:

        result = agent.solve(task["scenario_context"], qwen)



        submission.append(

            {

                "assembly_task_id": task["assembly_task_id"],

                "complexity_level": int(result.get("complexity_level", len(result.get("target_action_sequence", [])))),

                "target_action_sequence": result.get("target_action_sequence", []),

            }

        )



    for out_path in OUTPUT_PATH_CANDIDATES:

        out_dir = os.path.dirname(out_path)

        if out_dir:

            os.makedirs(out_dir, exist_ok=True)

        with open(out_path, "w") as f:

            json.dump(submission, f, indent=2)



    print(f"Saved {len(submission)} predictions.")

    print("Output files:")

    for out_path in OUTPUT_PATH_CANDIDATES:

        print(" -", out_path)





if __name__ == "__main__":

    main()

