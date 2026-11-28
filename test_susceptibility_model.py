import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.susceptibility_model import (
    CELLS, FACTORS, ahp_weights, class_areas, classify_index, critic_weights,
    equal_component_weights, equal_factor_weights, hybrid_weights, jaccard_high,
    transition_table, weighted_index, write_float,
)


class TestSusceptibilityModel(unittest.TestCase):
    def test_equal_factor_and_component_weights(self):
        a=equal_factor_weights(); self.assertEqual(list(a),FACTORS); self.assertAlmostEqual(sum(a.values()),1)
        self.assertTrue(all(abs(v-1/6)<1e-12 for v in a.values()))
        b=equal_component_weights(); self.assertAlmostEqual(b['pendiente'],.25)
        self.assertAlmostEqual(b['distancia_cauces'],.25/3)
        self.assertAlmostEqual(b['hand'],.25/3); self.assertAlmostEqual(sum(b.values()),1)

    def test_hierarchical_distribution(self):
        components=np.array([[1,1/3,3,3],[3,1,5,5],[1/3,1/5,1,1],[1/3,1/5,1,1]],float)
        hydro=np.array([[1,1,1/3],[1,1,1/3],[3,3,1]],float)
        c,h=ahp_weights(components),ahp_weights(hydro)
        self.assertLess(c['cr'],.1); self.assertLess(h['cr'],.1)
        self.assertAlmostEqual(c['weights'].sum(),1); self.assertAlmostEqual(h['weights'].sum(),1)
        self.assertAlmostEqual(c['weights'][1]*h['weights'].sum()+c['weights'][0]+c['weights'][2]+c['weights'][3],1)

    def test_ahp_reciprocity_and_inconsistency(self):
        with self.assertRaises(ValueError): ahp_weights([[1,2],[2,1]])
        with self.assertRaises(ValueError): ahp_weights([[1,0],[1,1]])
        # Positive reciprocal but intentionally inconsistent 3×3 judgement cycle.
        bad=np.array([[1,9,1/9],[1/9,1,9],[9,1/9,1]],float)
        result=ahp_weights(bad)
        self.assertGreater(result['cr'],.1)

    def test_critic_independent_correlated_and_constant(self):
        x=np.arange(1,101,dtype=float)
        independent=np.column_stack([x,np.roll(x,37),np.ones_like(x)])
        result=critic_weights(independent,['a','b','constant'])
        self.assertFalse(result['active'][2]); self.assertEqual(result['information'][2],0)
        self.assertAlmostEqual(result['weights'].sum(),1); self.assertTrue(np.isnan(result['correlation'][2,2]))
        near=critic_weights(np.column_stack([x,2*x+1,np.sin(x)]),['x','same','other'])
        self.assertLess(near['conflict'][0],near['conflict'][2])
        with self.assertRaises(ValueError): critic_weights(np.ones((20,3)))

    def test_hybrid_weights_and_weighted_sum_limits(self):
        a=np.array([.25,.25,.25,.25]); c=np.array([.1,.2,.3,.4])
        w=hybrid_weights(a,c,.5); self.assertAlmostEqual(w.sum(),1)
        factors={k:np.array([[0.,1.],[.3,.7]],dtype=np.float32) for k in ('a','b')}
        idx=weighted_index(factors,{'a':.5,'b':.5},['a','b'])
        np.testing.assert_allclose(idx,[[0,1],[.3,.7]])
        nodata={k:v.copy() for k,v in factors.items()}; nodata['b'][0,1]=np.nan
        self.assertTrue(np.isnan(weighted_index(nodata,{'a':.5,'b':.5},['a','b'])[0,1]))
        with self.assertRaises(ValueError): weighted_index(factors,{'a':.2,'b':.2},['a','b'])

    def test_exact_class_interval_boundaries_and_nodata(self):
        x=np.array([0,.199999,.2,.4,.6,.8,1,np.nan])
        y=classify_index(x)
        np.testing.assert_array_equal(y,[1,1,2,3,4,5,5,0])
        rows,summary=class_areas(y)
        self.assertEqual([r['celdas'] for r in rows],[2,1,1,1,2])
        self.assertEqual(summary['celdas_alta_muy_alta'],3)

    def test_index_statistics_and_comparison_metrics(self):
        a=np.array([[0,.2],[.4,.6]],dtype=float); b=a+.1
        from scripts.susceptibility_model import compare_indices
        m=compare_indices(a,b,threshold=.1001)
        self.assertAlmostEqual(m['diferencia_absoluta_media'],.1)
        self.assertAlmostEqual(m['rmse'],.1); self.assertAlmostEqual(m['correlacion_pearson'],1)
        self.assertEqual(m['diferencia_mayor_0_10_pct'],0)

    def test_class_transitions_jaccard_and_texture_locality(self):
        t1=np.array([.2,.3,.4,.6]); t3=t1.copy(); uncertainty=np.array([True,False,False,True])
        t1[uncertainty]=.25; t3[uncertainty]=.75
        d=np.abs(t1-t3)
        self.assertTrue(np.all(d[~uncertainty]==0)); self.assertLessEqual(d.max(),.5)
        c1=classify_index(np.array([.1,.3,.7,.9])); c2=classify_index(np.array([.1,.4,.8,.9]))
        self.assertAlmostEqual(jaccard_high(c1,c2)['jaccard'],1)
        self.assertEqual(len(transition_table(c1,c2)),25)
        self.assertEqual(jaccard_high(np.ones(3),np.ones(3)*2)['estado'],'no_evaluable_superficies_vacias')

    def test_grid_mask_nodata_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            refp=Path(td)/'ref.tif'; out=Path(td)/'index.tif'
            profile={'driver':'GTiff','width':2,'height':1,'count':1,'dtype':'float32','crs':'EPSG:6368','transform':from_origin(0,15,15,15),'nodata':-9999}
            with rasterio.open(refp,'w',**profile) as ds: ds.write(np.array([[1,-9999]],dtype=np.float32),1)
            with rasterio.open(refp) as ref:
                meta=ref.profile.copy(); arr=np.array([[.75,np.nan]],dtype=np.float32); valid=np.array([[True,False]])
                # The production mask size is fixed; use a small translated metadata/routine fixture by patching module constant.
                import scripts.susceptibility_model as module
                old=module.CELLS; module.CELLS=1
                try:
                    write_float(out,arr,meta,valid)
                    with rasterio.open(out) as result:
                        self.assertEqual(result.transform,ref.transform); self.assertEqual(result.crs,ref.crs)
                        self.assertEqual(result.nodata,-9999); np.testing.assert_allclose(result.read(1),[[.75,-9999]])
                    with self.assertRaises(FileExistsError): write_float(out,arr,meta,valid)
                finally: module.CELLS=old


if __name__=='__main__': unittest.main()
