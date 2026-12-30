import random
from honest_ml.nn import MLP
from train import points, labels, average_loss, train

def run(scale, seed, equal = False):
    
    random.seed(seed)
    net = MLP(2, 4, 2, scale)
    if equal:
        for p in net.parameters():
            p.data = 0.5
    start = average_loss(net, points, labels).data
    train(net, points, labels, 0.5, 101, False)
    end = average_loss(net, points, labels).data
    
    return start, end, net


if __name__ == "__main__":
    
    for scale in [0.01, 1, 20]:
        for i in range(5):
            start, end, net = run(scale, i)
            print(f"Scale= {scale}, Seed= {i}, starting loss= {start:.3f}, end loss= {end:.3f}")
            
    start, end, net = run(1, 0, True)
    print(start, end)
            
            
    for n in net.hidden.neurons:
        print([w.data for w in n.w])
    