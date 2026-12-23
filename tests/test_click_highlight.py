import unittest
import numpy as np
from click_highlight import Clicks, DURATION, HOLD, paint, ring


class ClickTests(unittest.TestCase):
    def setUp(self):
        self.now, self.at, self.states, self.allowed = 0.0, (50, 60), {}, True
        self.clicks = Clicks(lambda x, y: self.allowed, lambda code: self.states.get(code, 0), lambda: self.at, lambda: self.now)
        self.left, self.right = self.clicks.buttons['left'], self.clicks.buttons['right']

    def look(self, after=0.01, **states):
        self.now += after
        self.states = {getattr(self, name): value for name, value in states.items()}
        return self.clicks.visible()

    def test_ring_stays_where_the_click_was_and_ends(self):
        self.assertEqual(self.look(left=0x8001), [('left', 0, 50, 60)])
        self.at = 90, 90
        button, step, x, y = self.look(after=DURATION / 2)[0]
        self.assertEqual((button, x, y), ('left', 50, 60))
        self.assertGreater(step, 5)
        self.assertEqual(self.look(after=DURATION), [])

    def test_quick_and_double_clicks(self):
        self.assertEqual(len(self.look(right=1)), 1)
        self.assertEqual([item[0] for item in self.look(after=0.1, right=1)], ['right', 'right'])

    def test_held_button_follows_the_pointer(self):
        self.look(left=0x8001)
        self.at = 200, 210
        self.assertIn(('left', None, 200, 210), self.look(after=HOLD, left=0x8000))
        self.assertNotIn(('left', None, 200, 210), self.look())

    def test_rejected_click_shows_nothing_even_when_held(self):
        self.allowed = False
        self.assertEqual(self.look(left=0x8001), [])
        self.allowed = True
        self.assertEqual(self.look(after=1, left=0x8000), [])

    def test_paint_uses_the_button_colour_and_is_clipped(self):
        frame = np.full((120, 160, 4), 255, np.uint8)
        paint(frame, ring('left', None, 1.0), 80, 60)
        blue, green, red, _ = frame[60, 80 + 12].tolist()
        self.assertTrue(red > 240 and green < 120 and blue < 120, (red, green, blue))
        self.assertEqual(frame[60, 80].tolist(), [255] * 4)
        for x, y in ((0, 0), (159, 119), (-20, 60), (500, 500)):
            paint(frame, ring('right', 3, 1.5), x, y)


if __name__ == '__main__':
    unittest.main()
