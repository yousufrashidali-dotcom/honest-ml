import math

def loss(w, b):
    
    m = 3*w
    z = m+b
    r = z-4
    l = r**2
    
    return l

print(loss(4,-1))
 
h = 0.001

dw = (loss(4+h, -1) - loss(4-h, -1))/(2*h)
db = (loss(4, -1+h) - loss(4, -1-h))/(2*h)

print(round(dw,3), round(db,3))


def softmax_loss(cat, dog, bird):
    
    e_cat = math.exp(cat)
    e_dog = math.exp(dog)
    e_bird = math.exp(bird)
    
    return -math.log((e_cat)/(e_cat+e_dog+e_bird))

print(softmax_loss(2, 1, 0))

dc = (softmax_loss(2+h, 1, 0) - softmax_loss(2-h, 1, 0))/(2*h)
dd = (softmax_loss(2, 1+h,0) - softmax_loss(2, 1-h, 0))/(2*h)
dbird = (softmax_loss(2, 1, h) - softmax_loss(2, 1, -h))/(2*h)

print(round(dc, 3), round(dd, 3), round(dbird, 3))