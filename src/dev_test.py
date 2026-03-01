
import json

import os

from llm_engine import qwen

from student_agent import AssemblyAgent

from evaluator import calcular_score_plan



DATA_CANDIDATES = ["Examples.json", "data/Examples.json"]



def resolve_existing_path(candidates):

    for p in candidates:

        if os.path.exists(p):

            return p

    return candidates[0]



def main(n_casos=10):

    archivo_desarrollo = resolve_existing_path(DATA_CANDIDATES)

    print(f"Cargando dataset de desarrollo: {archivo_desarrollo}")



    with open(archivo_desarrollo, "r") as f:

        casos = json.load(f)



    agente = AssemblyAgent()

    puntaje_total = 0.0

    casos_evaluados = min(n_casos, len(casos))



    print("-" * 60)

    for i in range(casos_evaluados):

        caso = casos[i]

        print(f"Evaluando Tarea ID: {caso['assembly_task_id']} (Longitud optima: {caso['complexity_level']})")



        resultado = agente.solve(caso["scenario_context"], qwen)

        plan_generado = resultado["target_action_sequence"]

        plan_optimo = caso["target_action_sequence"]



        score = calcular_score_plan(plan_generado, plan_optimo)

        puntaje_total += score



        print("Plan Generado:", plan_generado)

        print("Plan Optimo  :", plan_optimo)

        print("complexity_level generado:", resultado["complexity_level"])

        print(f"Score obtenido: {score} / 10.0\n")



    promedio = puntaje_total / casos_evaluados

    print("-" * 60)

    print(f"Puntaje Promedio en Desarrollo: {round(promedio, 2)} / 10.0")



if __name__ == "__main__":

    main(3)

