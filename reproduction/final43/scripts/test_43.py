"""실제 재현과 작은 가상 예제의 차이를 구분한다. CPU · 표준 라이브러리만 사용."""
import unittest
from .ensemble import average_yolo, fuse, yolo_b
from .verify import pair
from .reproduce_43 import reproduce


class Rules(unittest.TestCase):
    def test_empty_background(self):
        self.assertEqual(yolo_b([(1,.1,(0,0,30,30))], False), [])
        self.assertEqual(fuse([], [], [], (100,100), False), [])
        self.assertEqual(len(yolo_b([(1,.1,(0,0,30,30))], True)), 1)

    def test_use_aux_once(self):
        # 두 E33 후보의 IoU는 0.667로 중복 제거를 통과하며 둘 다 E24와 겹친다.
        rows = [(1,.9,(0,0,100,100)), (1,.7,(20,0,120,100))]
        pred = average_yolo(rows, [(1,.8,(9,0,109,100))], True)
        self.assertEqual(pred[0], (1,.9,(4.5,0,104.5,100)))
        self.assertEqual(pred[1], rows[1])

    def test_shift_without_reclassification(self):
        a, b = [(5,.9,(10,10,60,60))], [(5,.9,(13,10,63,60))]
        rt = [(7,.99,(11,10,61,60)), (5,.8,(13,10,63,60))]
        self.assertEqual(fuse(a,b,rt,(100,100)), [(5,.9,(11.2,10,50,50))])

    def test_one_to_one(self):
        row = ((2,2,10,10), .8)
        self.assertEqual(len(list(pair([row, row],[row]))),1)

    def test_saved_predictions(self):
        self.assertEqual(len(reproduce().splitlines()),4306)


if __name__ == '__main__':
    unittest.main()
