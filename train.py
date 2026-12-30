from honest_ml.nn import MLP
from honest_ml.engine import softmax_cross_entropy, Value
import random

points = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
labels = [0, 1, 1, 0]
    
    
def average_loss(net, points, labels) -> Value:
    
    total = 0
    for p, l in zip(points, labels):
        total += softmax_cross_entropy(net(p), l)
        
    return total/Value(len(points))


def train(net, points, labels, learning_rate, steps, show = True):
    
    for step in range(steps):
        
        loss= average_loss(net, points, labels)
        
        if step%10 == 0 and show :
            print(step, "Average Loss: ", loss.data)
            
        for p in net.parameters():
            p.grad =0

        loss.backward()
        for p in net.parameters():
            p.data = p.data -learning_rate * p.grad
    
    
    
def predict(net, x):
    
    scores = net(x)
    for i in range(len(scores)):
        scores[i] = scores[i].data
    
    highest = max(scores)
    return scores.index(highest)

if __name__ == "__main__":
    
    random.seed(0)
    


    net = MLP(2, 4, 2)

    train(net, points, labels, 0.5, 101)

    print([predict(net, x) for x in points])
        
    for learning_rate in [0.01, 0.5, 20]:
        
        random.seed(0)
        print("Learning Rate: ", learning_rate)
        net = MLP(2, 4, 2)
        train(net, points, labels, learning_rate, 101)
        print([predict(net, x) for x in points])
