import torch

M = 10
M2 = 2
N = 1000
a = torch.zeros((N,))
for idx in range(N):
    ranking = torch.randperm(M)
    ranking2 = torch.randperm(M2)
    print(ranking2)
    loc1 = torch.where(ranking == 0)
    loc2 = torch.where(ranking == 1)
    a[idx] = 0 if loc1 >= loc2 else 1

print(a.sum()/N)

