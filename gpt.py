import torch


with open('hi.txt','r',encoding='utf-8') as f:
    text = f.read()

print(f"Lenght of string ",len(text))

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

encode = lambda s : [stoi[c] for c in s]
decode = lambda l : ''.join([itos[i] for i in l])

data = torch.tensor(encode(text),dtype=torch.long)

n = int(0.9 *len(data))
train_data = data[:n] 
val_data = data[n:]


block_size = 8
print(data[:block_size+1])


x = train_data[:block_size]
y = train_data[1:block_size+1]

for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    print(f"If the input of the Context is {context} the predicted Next value will be : {target}")


torch.manual_seed(1337)
batch_size = 4
block_size = 8

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data)-block_size , (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size+1] for i in ix])
    return x,y,ix

xb,yb,ixx = get_batch("train")
print(ixx)
print(xb.shape)
print(xb)

print(yb.shape)
print(yb)

for b in range(batch_size):
    for t in range(block_size):
        context = xb[b ,:t+1]
        target = yb[b,t]
        print(f"When the input is {context.tolist()} the result will be : {target}")














































# print(data.shape,data.dtype)
# print(data[:1000])

# print(encode("Karthi"))
# print(decode([23, 33, 50, 52, 40, 41]))