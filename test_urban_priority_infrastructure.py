import unittest

import numpy as np
from affine import Affine
from shapely.geometry import LineString, Point, box

from scripts.urban_priority_infrastructure import (deduplicate_candidates, line_length_summary,
    normalize_road_name, polygon_raster_summary, polygonize_components, priority_components,
    representative_inside, unique_line_groups)


class UrbanPriorityInfrastructureTests(unittest.TestCase):
    def test_line_polygon_overlap_length_and_percent(self):
        line=LineString([(0,1),(10,1)])
        stat=line_length_summary(line,box(0,0,10,2),box(2,0,6,2))
        self.assertEqual(stat['length_domain_m'],10)
        self.assertEqual(stat['length_priority_m'],4)
        self.assertEqual(stat['priority_percent'],40)

    def test_duplicate_line_records_dissolved_by_official_id(self):
        rows=[{'CVEGEO':'1','CVEVIAL':'V1','geometry':LineString([(0,0),(5,0)])},
              {'CVEGEO':'2','CVEVIAL':'V1','geometry':LineString([(4,0),(9,0)])}]
        grouped=unique_line_groups(rows,'CVEVIAL')
        self.assertEqual(len(grouped),1)
        self.assertEqual(grouped[0]['geometry'].length,9)
        self.assertEqual(grouped[0]['source_feature_count'],2)

    def test_area_summary_keeps_nodata_distinct_from_valid_no_priority(self):
        values=np.array([[0,1],[2,0]])
        valid=np.array([[1,1],[0,1]],dtype=bool)
        domain=np.ones((2,2),dtype=bool)
        priority=np.array([[0,1],[1,0]],dtype=bool)
        s=polygon_raster_summary(values,valid,domain,priority,cell_area_m2=225)
        self.assertEqual(s['valid_cells'],3);self.assertEqual(s['nodata_cells'],1)
        self.assertEqual(s['no_priority_cells'],2);self.assertEqual(s['priority_cells'],1)

    def test_priority_component_order_and_polygonization(self):
        mask=np.array([[1,0,1],[1,0,0],[0,0,0]],dtype=bool)
        labels,catalog=priority_components(mask,connectivity=8)
        self.assertEqual(catalog[0]['sector_id'],'S001');self.assertEqual(catalog[0]['cells'],2)
        polys=polygonize_components(labels,Affine(1,0,0,0,-1,3))
        self.assertEqual(set(polys),{1,2})
        self.assertAlmostEqual(polys[1].area,2)

    def test_representative_point_inside_sector(self):
        geom=box(0,0,2,1).difference(box(0.5,0,1.5,1))
        self.assertTrue(geom.contains(representative_inside(geom)))

    def test_candidate_deduplication_retains_all_relations(self):
        rows=[{'geometry':Point(0,0),'criterion':'road_sector','road_id':'V1','sector_id':'S001'},
              {'geometry':Point(5,0),'criterion':'road_stream','road_id':'V2','stream_id':'H1','distance_to_stream_m':0.0},
              {'geometry':Point(6,0),'criterion':'nearest_stream','stream_id':'H2','distance_to_stream_m':12.5}]
        got=deduplicate_candidates(rows,tolerance_m=10)
        self.assertEqual(len(got),1)
        self.assertEqual(got[0]['road_id_set'],'V1;V2')
        self.assertEqual(got[0]['sector_id_set'],'S001')
        self.assertEqual(got[0]['stream_id_set'],'H1;H2')
        self.assertEqual(got[0]['distance_to_stream_m'],0.0)

    def test_missing_road_name_uses_official_id_not_invented_name(self):
        self.assertEqual(normalize_road_name('Ninguno','0012'),'Sin nombre (CVEVIAL 0012)')
        self.assertEqual(normalize_road_name('Av. Ejemplo','V9'),'Av. Ejemplo')


if __name__=='__main__':
    unittest.main()
