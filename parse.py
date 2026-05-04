import json
with open('c:/seperate/results.json', 'r', encoding='utf-16') as f:
    for line in f:
        try:
            data = json.loads(line.strip())
            print("ID:", data.get('id'), "TITLE:", data.get('title'), "DURATION:", data.get('duration'))
        except Exception as e:
            pass
