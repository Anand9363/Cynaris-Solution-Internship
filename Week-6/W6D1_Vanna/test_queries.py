
# test_queries.py

from vanna_setup import get_vanna

vn = get_vanna()

questions = [

    "How many journey records are there?",

    "What is the total order value?",

    "What is the total quantity ordered?",

    "What is the overall OTIF percentage?",

    "Which five suppliers have the highest OTIF?",

    "Which product category generates the highest revenue?",

    "What is the average lead time for each route?",

    "Which routes have a distance greater than 500 km?",

    "Show monthly shipment and OTIF performance.",

    "Which suppliers have a defect rate greater than 5%?"

]

for number, question in enumerate(questions, start=1):

    print("\n" + "=" * 60)

    print(f"TEST {number}: {question}")

    print("=" * 60)

    try:

        # Generate SQL
        sql = vn.generate_sql(question=question)

        print("\nGENERATED SQL:")
        print(sql)

        if not isinstance(sql, str) or not sql.strip():
            print("No SQL generated.")
            continue

        # Execute the generated query
        result = vn.run_sql(sql)

        print("\nQUERY RESULT:")
        print(result)

        print("\nTEST COMPLETED")

    except Exception as error:

        print("TEST FAILED:", error)

print("\nALL 10 TESTS PROCESSED!")
