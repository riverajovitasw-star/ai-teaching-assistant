import pickle

with open('vectordb/textbook_index.pkl', 'rb') as f:
    data = pickle.load(f)

print('Type:', type(data))

if isinstance(data, dict):
    print('Keys:', list(data.keys()))
    for k in list(data.keys())[:3]:
        print(f'Key [{k}] type:', type(data[k]))
        if isinstance(data[k], list):
            print(f'Key [{k}] length:', len(data[k]))
            if data[k]:
                print(f'Key [{k}] first item:', str(data[k][0])[:300])
        elif isinstance(data[k], dict):
            print(f'Key [{k}] subkeys:', list(data[k].keys())[:5])

elif isinstance(data, list):
    print('List length:', len(data))
    if data:
        print('First item type:', type(data[0]))
        print('First item:', str(data[0])[:300])
        if isinstance(data[0], dict):
            print('First item keys:', list(data[0].keys()))

else:
    print('Unknown structure:', str(data)[:300])