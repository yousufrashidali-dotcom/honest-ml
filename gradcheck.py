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
