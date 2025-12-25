import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
from scipy.special import spherical_jn, spherical_yn
import matplotlib.pyplot as plt
class RCSCalculator:
    def __init__(self, D, f_min, f_max, num_points=1000):
        self.D = D
        self.r = D / 2
        self.f_min = f_min
        self.f_max = f_max
        self.num_points = num_points
        self.freqs = np.linspace(f_min, f_max, num_points)
        self.c = 3e8 
    def calculate_rcs(self):
        wavelengths = self.c / self.freqs
        k = 2 * np.pi / wavelengths
        rcs = []
        for i, freq in enumerate(self.freqs):
            kr = k[i] * self.r
            n_max = int(np.ceil(kr + 4 * (kr)**(1/3) + 2))
            total = 0j
            for n in range(1, n_max + 1):
                jn = spherical_jn(n, kr)
                jn_prev = spherical_jn(n-1, kr)
                yn = spherical_yn(n, kr)
                hn = jn + 1j * yn
                hn_prev = spherical_jn(n-1, kr) + 1j * spherical_yn(n-1, kr)
                a_n = jn / hn
                numerator = kr * jn_prev - n * jn
                denominator = kr * hn_prev - n * hn
                b_n = numerator / denominator
                term = (-1)**n * (n + 0.5) * (b_n - a_n)
                total += term
            sigma = (wavelengths[i]**2 / np.pi) * np.abs(total)**2
            rcs.append(sigma)
        return {
            'freq': self.freqs.tolist(),
            'lambda': wavelengths.tolist(),
            'rcs': rcs
        }
class ResultOutput:
    @staticmethod
    def save_to_xml(data, filename):
        root = ET.Element("rcs_results")
        root.set("xmlns", "http://example.com/rcs")
        root.set("version", "1.0")
        metadata = ET.SubElement(root, "metadata")
        ET.SubElement(metadata, "description").text = "Результаты расчета ЭПР идеально проводящей сферы"
        ET.SubElement(metadata, "num_points").text = str(len(data['freq']))
        data_element = ET.SubElement(root, "data")
        for i in range(len(data['freq'])):
            point = ET.SubElement(data_element, "point")
            ET.SubElement(point, "index").text = str(i + 1)
            ET.SubElement(point, "frequency_Hz").text = str(data['freq'][i])
            ET.SubElement(point, "wavelength_m").text = str(data['lambda'][i])
            ET.SubElement(point, "rcs_m2").text = str(data['rcs'][i])
        tree = ET.ElementTree(root)
        xml_str = ET.tostring(root, encoding='utf-8')
        dom = minidom.parseString(xml_str)
        pretty_xml = dom.toprettyxml(indent="  ")
        if not pretty_xml.startswith('<?xml'):
            pretty_xml = '<?xml version="1.0" encoding="utf-8"?>\n' + pretty_xml
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(pretty_xml)
    @staticmethod
    def plot_rcs(data, save_path=None):
        plt.figure(figsize=(10, 6))
        plt.plot(data['freq'], data['rcs'])
        plt.xlabel('Частота (Гц)')
        plt.ylabel('ЭПР (м²)')
        plt.title('ЭПР идеально проводящей сферы')
        plt.grid(True)
        if save_path:
            plt.savefig(save_path)
        plt.show()
def main():
    try:
        tree = ET.parse('task_rcs_01.xml')
        root = tree.getroot()
        D_elem = root.find('.//D') or root.find('D')
        fmin_elem = root.find('.//fmin') or root.find('fmin') or root.find('.//f_min') or root.find('f_min')
        fmax_elem = root.find('.//fmax') or root.find('fmax') or root.find('.//f_max') or root.find('f_max')
        if D_elem is None:
            variant = root.find('.//variant')
            if variant is not None:
                D_elem = variant.find('D')
                fmin_elem = variant.find('fmin') or variant.find('f_min')
                fmax_elem = variant.find('fmax') or variant.find('f_max')
        if D_elem is None:
            for elem in root.iter():
                if elem.tag.lower() == 'd' or elem.tag.lower() == 'diameter':
                    D_elem = elem
                elif elem.tag.lower() == 'fmin' or elem.tag.lower() == 'f_min' or elem.tag.lower() == 'frequency_min':
                    fmin_elem = elem
                elif elem.tag.lower() == 'fmax' or elem.tag.lower() == 'f_max' or elem.tag.lower() == 'frequency_max':
                    fmax_elem = elem
        if D_elem is None or fmin_elem is None or fmax_elem is None:
            print("Не удалось найти все необходимые параметры в XML-файле.")
            print("Найденные элементы в XML:")
            for elem in root.iter():
                print(f"  Тег: {elem.tag}, Текст: {elem.text}")
            return
        D = float(D_elem.text)
        f_min = float(fmin_elem.text)
        f_max = float(fmax_elem.text)
        print(f"Загруженные параметры: D={D}, f_min={f_min}, f_max={f_max}")
        calculator = RCSCalculator(D, f_min, f_max)
        result = calculator.calculate_rcs()
        ResultOutput.save_to_xml(result, 'rcs_result.xml')
        ResultOutput.plot_rcs(result, 'rcs_plot.png')
        
        print("Результаты сохранены в файл 'rcs_result.xml' в формате XML 1.0")
    except FileNotFoundError:
        print("Ошибка: Файл 'task_rcs_01.xml' не найден.")
    except ET.ParseError as e:
        print(f"Ошибка парсинга XML: {e}")
    except Exception as e:
        print(f"Произошла ошибка: {e}")
if __name__ == '__main__':
    main()