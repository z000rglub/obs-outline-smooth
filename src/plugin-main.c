/*
 * Valorant Outline Smooth v19 - filtre video OBS (GPU, optimise)
 *
 * Calibre ET verifie sur de vraies images Valorant : le contour ennemi est un
 * trait d'environ 1 pixel, souvent sombre ou pale (lavande), interrompu.
 *
 * Idee centrale : au lieu d'epaissir ce qui est detecte (ce qui donne de
 * grosses taches aux epaules et aux coudes), on extrait la LIGNE CENTRALE de
 * chaque trait, puis on la redessine avec UNE epaisseur unique reglable.
 * Resultat : meme epaisseur partout (tete = epaules = coudes).
 *
 *  Detect   : detection par TEINTE (angle de couleur) + saturation minimale
 *  Pool/Trust/RejDil : rejet des zones PLEINES (smokes, bulles)
 *  Grad/JBox: orientation de chaque trait
 *  Bridge   : liaison des interruptions entre morceaux ALIGNES
 *  Compose/Blur/Feat : masque binaire, lissage, fonction de crete
 *  Ridge    : ligne centrale (maximum local perpendiculaire au trait)
 *  Prune    : suppression des fragments trop courts
 *  Temporal : stabilite temporelle (anti-clignotement), adaptative au
 *             mouvement : lissage fort quand le trait ne fait que scintiller,
 *             mise a jour immediate quand le personnage bouge (pas de traine)
 *  Blur x2 + Final : epaisseur exacte, bords doux, dessin sur l'image
 *
 * La stabilite temporelle est reglable (0 = desactivee).
 *
 * REGLAGES (v19) : peu de curseurs, chacun regroupe plusieurs parametres internes.
 *
 * OPTIMISATIONS :
 *  - carte d'activite : les passes couteuses ne calculent RIEN en dehors de la
 *    zone proche des traits detectes (le contour occupe 1 a 5 % de l'image) ;
 *    le resultat est identique, le cout est proportionnel a la zone utile ;
 *  - cadence exacte de mises a jour du contour par seconde (jusqu'a 360) ;
 *    l'image du jeu, elle, reste a jour a chaque image ;
 *  - detection calculee directement a la resolution d'analyse (option
 *    "Rapide" : demi-resolution) et textures intermediaires a 1 canal.
 *
 * IMPORTANT : libobs EFFACE tous les parametres du shader a la fin de chaque
 * passe. apply_params() les re-applique avant CHAQUE passe.
 */
#include <obs-module.h>
#include <graphics/vec4.h>
#include <graphics/vec2.h>
#include <math.h>

OBS_DECLARE_MODULE()
OBS_MODULE_AUTHOR("you")

const char *obs_module_name(void) { return "Valorant Outline Smooth"; }
const char *obs_module_description(void)
{
	return "Contour continu et d'epaisseur uniforme des personnages (sortie stream uniquement)";
}

static const char *EFFECT_SRC =
	"uniform float4x4 ViewProj;\n"
	"uniform texture2d image;\n"
	"uniform texture2d mask_tex;\n"
	"uniform texture2d act_tex;\n"
	"uniform float2 texel;\n"
	"uniform float2 texel_full;\n"
	"uniform float2 texel_q;\n"
	"uniform float2 texel_src;\n"
	"uniform float down_s;\n"
	"uniform float act_step;\n"
	"uniform float2 blur_dir;\n"
	"uniform float4 target_color;\n"
	"uniform float4 out_color;\n"
	"uniform float hue_c0;\n"
	"uniform float hue_c1;\n"
	"uniform float sat_min;\n"
	"uniform float lum_min;\n"
	"uniform float fill_lo;\n"
	"uniform float gap_step;\n"
	"uniform float bridge;\n"
	"uniform float align_lo;\n"
	"uniform float align_hi;\n"
	"uniform float gain;\n"
	"uniform float rho;\n"
	"uniform float ridge_eps;\n"
	"uniform float gate0;\n"
	"uniform float prune_step;\n"
	"uniform float dil_p;\n"
	"uniform float dil_r;\n"
	"uniform float soft;\n"
	"uniform float strength;\n"
	"uniform float debug;\n"
	"uniform float tmp_a;\n"
	"uniform float tmp_k0;\n"
	"uniform float tmp_k1;\n"
	"\n"
	"sampler_state textureSampler {\n"
	"\tFilter = Linear;\n"
	"\tAddressU = Clamp;\n"
	"\tAddressV = Clamp;\n"
	"};\n"
	"\n"
	"struct VertData {\n"
	"\tfloat4 pos : POSITION;\n"
	"\tfloat2 uv : TEXCOORD0;\n"
	"};\n"
	"\n"
	"VertData VSDefault(VertData v_in)\n"
	"{\n"
	"\tVertData o;\n"
	"\to.pos = mul(float4(v_in.pos.xyz, 1.0), ViewProj);\n"
	"\to.uv = v_in.uv;\n"
	"\treturn o;\n"
	"}\n"
	"\n"
	"/* 1 - Detection par TEINTE (angle de couleur) + saturation minimale :\n"
	" * independante de la luminosite, retrouve les parties sombres ET pales.\n"
	" * Calculee DIRECTEMENT a la resolution d'analyse (maximum sur s x s pixels) :\n"
	" * les traits de 1 pixel restent des traits de 1 pixel d'analyse. */\n"
	"float4 PSDetect(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat3 t3 = target_color.rgb;\n"
	"\tfloat tm = (t3.r + t3.g + t3.b) / 3.0;\n"
	"\tfloat3 td = t3 - tm;\n"
	"\tfloat tdn = length(td) + 0.0001;\n"
	"\tfloat m = 0.0;\n"
	"\tfor (int y = 0; y < 4; y++) {\n"
	"\t\tfor (int x = 0; x < 4; x++) {\n"
	"\t\t\tif ((float)x < down_s && (float)y < down_s) {\n"
	"\t\t\t\tfloat2 o = (float2((float)x, (float)y) + 0.5 - 0.5 * down_s) * texel_src;\n"
	"\t\t\t\tfloat3 c = image.SampleLevel(textureSampler, v_in.uv + o, 0.0).rgb;\n"
	"\t\t\t\tfloat cm = (c.r + c.g + c.b) / 3.0;\n"
	"\t\t\t\tfloat3 d = c - cm;\n"
	"\t\t\t\tfloat dn = length(d) + 0.0001;\n"
	"\t\t\t\tfloat cs = dot(d / dn, td / tdn);\n"
	"\t\t\t\tfloat mx = max(c.r, max(c.g, c.b));\n"
	"\t\t\t\tfloat mn = min(c.r, min(c.g, c.b));\n"
	"\t\t\t\tfloat sat = (mx - mn) / (mx + 0.0001);\n"
	"\t\t\t\tfloat hue = smoothstep(hue_c0, hue_c1, cs);\n"
	"\t\t\t\tfloat val = hue * smoothstep(sat_min, sat_min + 0.12, sat) * smoothstep(lum_min, lum_min + 0.18, mx);\n"
	"\t\t\t\tm = max(m, val);\n"
	"\t\t\t}\n"
	"\t\t}\n"
	"\t}\n"
	"\treturn float4(0.0, 0.0, 0.0, m);\n"
	"}\n"
	"\n"
	"/* 2 - Reduction x2 : moyenne (r) et maximum (g) de 2x2 pixels */\n"
	"float4 PSPool(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat2 o = texel_full * 0.5;\n"
	"\tfloat a0 = image.Sample(textureSampler, v_in.uv + float2(-o.x, -o.y)).a;\n"
	"\tfloat a1 = image.Sample(textureSampler, v_in.uv + float2(o.x, -o.y)).a;\n"
	"\tfloat a2 = image.Sample(textureSampler, v_in.uv + float2(-o.x, o.y)).a;\n"
	"\tfloat a3 = image.Sample(textureSampler, v_in.uv + float2(o.x, o.y)).a;\n"
	"\tfloat avg = (a0 + a1 + a2 + a3) * 0.25;\n"
	"\tfloat mxv = max(max(a0, a1), max(a2, a3));\n"
	"\treturn float4(avg, mxv, 0.0, 0.0);\n"
	"}\n"
	"\n"
	"/* 2b - Carte d'activite (quart de resolution) : ou y a-t-il des traits ?\n"
	" * Les passes couteuses ne calculent rien en dehors de cette zone. */\n"
	"float4 PSActInit(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat2 o = texel * 0.5;\n"
	"\tfloat a0 = image.Sample(textureSampler, v_in.uv + float2(-o.x, -o.y)).g;\n"
	"\tfloat a1 = image.Sample(textureSampler, v_in.uv + float2(o.x, -o.y)).g;\n"
	"\tfloat a2 = image.Sample(textureSampler, v_in.uv + float2(-o.x, o.y)).g;\n"
	"\tfloat a3 = image.Sample(textureSampler, v_in.uv + float2(o.x, o.y)).g;\n"
	"\tfloat a = max(max(a0, a1), max(a2, a3));\n"
	"\treturn float4(a, a, a, a);\n"
	"}\n"
	"\n"
	"float4 PSActDil(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat m = 0.0;\n"
	"\tfor (int y = -1; y <= 1; y++) {\n"
	"\t\tfor (int x = -1; x <= 1; x++) {\n"
	"\t\t\tfloat2 o = float2((float)x, (float)y) * texel_q * act_step;\n"
	"\t\t\tm = max(m, image.Sample(textureSampler, v_in.uv + o).a);\n"
	"\t\t}\n"
	"\t}\n"
	"\treturn float4(m, m, m, m);\n"
	"}\n"
	"\n"
	"/* 3 - Zones PLEINES (smokes, bulles) : densite locale elevee */\n"
	"float4 PSTrust(VertData v_in) : TARGET\n"
	"{\n"
	"\t/* zone sans aucun trait a proximite : rien a calculer */\n"
	"\tif (act_tex.Sample(textureSampler, v_in.uv).a < 0.02)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat dens = image.SampleLevel(textureSampler, v_in.uv, 0.0).r;\n"
	"\tfloat d68 = 0.0;\n"
	"\tfor (int k = 0; k < 8; k++) {\n"
	"\t\tfloat ang = (float)k * 0.78539816;\n"
	"\t\tfloat2 d = float2(cos(ang), sin(ang)) * texel;\n"
	"\t\tdens += image.SampleLevel(textureSampler, v_in.uv + d * 2.0, 0.0).r;\n"
	"\t\tdens += image.SampleLevel(textureSampler, v_in.uv + d * 4.0, 0.0).r;\n"
	"\t\tdens += image.SampleLevel(textureSampler, v_in.uv + d * 6.0, 0.0).r;\n"
	"\t\tfloat ang2 = ang + 0.2;\n"
	"\t\tfloat2 d2 = float2(cos(ang2), sin(ang2)) * texel;\n"
	"\t\td68 += image.SampleLevel(textureSampler, v_in.uv + d2 * 7.0, 0.0).r;\n"
	"\t}\n"
	"\tdens = max(dens / 25.0, 1.5 * (d68 / 8.0));\n"
	"\tfloat rej = smoothstep(fill_lo, fill_lo + 0.2, dens);\n"
	"\treturn float4(rej, 0.0, 0.0, 0.0);\n"
	"}\n"
	"\n"
	"/* 4 - Etend la zone rejetee (bord flou des smokes) et applique le rejet */\n"
	"float4 PSRejDil(VertData v_in) : TARGET\n"
	"{\n"
	"\tif (act_tex.Sample(textureSampler, v_in.uv).a < 0.02)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat rej = mask_tex.SampleLevel(textureSampler, v_in.uv, 0.0).r;\n"
	"\tfor (int k = 0; k < 8; k++) {\n"
	"\t\tfloat ang = (float)k * 0.78539816;\n"
	"\t\tfloat2 d = float2(cos(ang), sin(ang)) * texel;\n"
	"\t\trej = max(rej, mask_tex.SampleLevel(textureSampler, v_in.uv + d * 3.0, 0.0).r);\n"
	"\t\trej = max(rej, mask_tex.SampleLevel(textureSampler, v_in.uv + d * 6.0, 0.0).r);\n"
	"\t}\n"
	"\tfloat mxv = image.SampleLevel(textureSampler, v_in.uv, 0.0).g;\n"
	"\tfloat t = mxv * (1.0 - rej);\n"
	"\treturn float4(t, rej, 0.0, 0.0);\n"
	"}\n"
	"\n"
	"/* 5 - Gradient du trait (pour connaitre son orientation) */\n"
	"float4 PSGrad(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat t = image.Sample(textureSampler, v_in.uv).r;\n"
	"\tfloat gx = (image.Sample(textureSampler, v_in.uv + float2(texel.x, 0.0)).r -\n"
	"\t\t    image.Sample(textureSampler, v_in.uv - float2(texel.x, 0.0)).r) * 0.5;\n"
	"\tfloat gy = (image.Sample(textureSampler, v_in.uv + float2(0.0, texel.y)).r -\n"
	"\t\t    image.Sample(textureSampler, v_in.uv - float2(0.0, texel.y)).r) * 0.5;\n"
	"\treturn float4(gx * gx, gy * gy, gx * gy, t);\n"
	"}\n"
	"\n"
	"/* 6 - Lissage 3x3 du tenseur d'orientation */\n"
	"float4 PSJBox(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat3 acc = float3(0.0, 0.0, 0.0);\n"
	"\tfor (int y = -1; y <= 1; y++) {\n"
	"\t\tfor (int x = -1; x <= 1; x++) {\n"
	"\t\t\tfloat2 o = float2((float)x, (float)y) * texel;\n"
	"\t\t\tacc += image.Sample(textureSampler, v_in.uv + o).rgb;\n"
	"\t\t}\n"
	"\t}\n"
	"\tfloat t = image.Sample(textureSampler, v_in.uv).a;\n"
	"\treturn float4(acc / 9.0, t);\n"
	"}\n"
	"\n"
	"float align_w(float3 j, float c2a, float s2a)\n"
	"{\n"
	"\tfloat tr = j.x + j.y + 0.000001;\n"
	"\tfloat c2 = -(j.x - j.y) / tr;\n"
	"\tfloat s2 = -2.0 * j.z / tr;\n"
	"\tfloat al = 0.5 * (1.0 + c2 * c2a + s2 * s2a);\n"
	"\treturn smoothstep(align_lo, align_hi, al);\n"
	"}\n"
	"\n"
	"/* 7 - Liaison des interruptions : uniquement entre morceaux ALIGNES\n"
	" * (dans le prolongement l'un de l'autre), jamais entre deux traits paralleles */\n"
	"float4 PSBridge(VertData v_in) : TARGET\n"
	"{\n"
	"\tif (act_tex.Sample(textureSampler, v_in.uv).a < 0.02)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat best = 0.0;\n"
	"\tfor (int k = 0; k < 6; k++) {\n"
	"\t\tfloat ang = (float)k * 0.52359878;\n"
	"\t\tfloat2 dir = float2(cos(ang), sin(ang)) * texel * gap_step;\n"
	"\t\tfloat c2a = cos(2.0 * ang);\n"
	"\t\tfloat s2a = sin(2.0 * ang);\n"
	"\t\tfloat a = 0.0;\n"
	"\t\tfloat b = 0.0;\n"
	"\t\tfor (int i = 1; i <= 6; i++) {\n"
	"\t\t\tfloat fi = (float)i;\n"
	"\t\t\tfloat4 p = image.SampleLevel(textureSampler, v_in.uv + dir * fi, 0.0);\n"
	"\t\t\tfloat4 q = image.SampleLevel(textureSampler, v_in.uv - dir * fi, 0.0);\n"
	"\t\t\ta = max(a, p.a * align_w(p.rgb, c2a, s2a));\n"
	"\t\t\tb = max(b, q.a * align_w(q.rgb, c2a, s2a));\n"
	"\t\t}\n"
	"\t\tbest = max(best, min(a, b));\n"
	"\t}\n"
	"\tfloat rej = mask_tex.SampleLevel(textureSampler, v_in.uv, 0.0).g;\n"
	"\treturn float4(best * bridge, rej, 0.0, 0.0);\n"
	"}\n"
	"\n"
	"/* 8 - Composition du masque (pleine res) : trait detecte hors zones rejetees\n"
	" * + liaisons, rendu binaire (traits fins et epais a egalite) */\n"
	"float4 PSCompose(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat m0 = image.Sample(textureSampler, v_in.uv).a;\n"
	"\tfloat4 bb = mask_tex.Sample(textureSampler, v_in.uv);\n"
	"\tfloat m = max(m0 * (1.0 - bb.g), bb.r);\n"
	"\tm = smoothstep(0.08, 0.40, m);\n"
	"\treturn float4(m, m, m, m);\n"
	"}\n"
	"\n"
	"/* 9 et 10 - Flou gaussien separable (pleine res) */\n"
	"float4 PSBlur(VertData v_in) : TARGET\n"
	"{\n"
	"\tif (act_tex.Sample(textureSampler, v_in.uv).a < 0.02)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat acc = 0.0;\n"
	"\tfloat wsum = 0.0;\n"
	"\tfor (int k = -4; k <= 4; k++) {\n"
	"\t\tfloat fk = (float)k;\n"
	"\t\tfloat w = exp(-(fk * fk) / 5.12);\n"
	"\t\tacc += w * image.SampleLevel(textureSampler, v_in.uv + blur_dir * fk, 0.0).r;\n"
	"\t\twsum += w;\n"
	"\t}\n"
	"\tfloat b = acc / wsum;\n"
	"\treturn float4(b, b, b, b);\n"
	"}\n"
	"\n"
	"/* 11 - Fonction de crete : trait fin = son flou ; trait epais = distance au\n"
	" * bord (crete nette au milieu). r = filtre de sensibilite, a = F */\n"
	"float4 PSFeat(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat b = mask_tex.Sample(textureSampler, v_in.uv).r * gain;\n"
	"\tif (b < 0.003)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat dist = 0.0;\n"
	"\tfloat m0 = image.SampleLevel(textureSampler, v_in.uv, 0.0).r;\n"
	"\tfor (int r = 1; r <= 4; r++) {\n"
	"\t\tfloat e = m0;\n"
	"\t\tfor (int k = 0; k < 8; k++) {\n"
	"\t\t\tfloat ang = (float)k * 0.78539816;\n"
	"\t\t\tfloat2 d = float2(cos(ang), sin(ang)) * texel_full * (float)r;\n"
	"\t\t\te = min(e, image.SampleLevel(textureSampler, v_in.uv + d, 0.0).r);\n"
	"\t\t}\n"
	"\t\tdist += e;\n"
	"\t}\n"
	"\tfloat f = b + dist * 0.25;\n"
	"\tfloat gate = smoothstep(gate0, gate0 + 0.15, min(b, 1.5));\n"
	"\treturn float4(gate, f, 0.0, 0.0);\n"
	"}\n"
	"\n"
	"/* 12 - Ligne centrale : maximum local PERPENDICULAIREMENT au trait */\n"
	"float4 PSRidge(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat4 ft = image.Sample(textureSampler, v_in.uv);\n"
	"\tif (ft.r < 0.001)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat f = ft.g;\n"
	"\tfloat4 j = mask_tex.SampleLevel(textureSampler, v_in.uv, 0.0);\n"
	"\tfloat tr = j.x + j.y + 0.000001;\n"
	"\tfloat c2 = -(j.x - j.y) / tr;\n"
	"\tfloat s2 = -2.0 * j.z / tr;\n"
	"\tfloat coh = sqrt(c2 * c2 + s2 * s2) * smoothstep(0.00001, 0.001, tr);\n"
	"\tfloat th = 0.5 * atan2(s2, c2);\n"
	"\tfloat2 n = float2(-sin(th), cos(th)) * texel_full;\n"
	"\tfloat maxn = 0.0;\n"
	"\tfor (int i = 1; i <= 3; i++) {\n"
	"\t\tfloat d = rho * (float)i / 3.0;\n"
	"\t\tmaxn = max(maxn, image.SampleLevel(textureSampler, v_in.uv + n * d, 0.0).g);\n"
	"\t\tmaxn = max(maxn, image.SampleLevel(textureSampler, v_in.uv - n * d, 0.0).g);\n"
	"\t}\n"
	"\tfloat maxi = 0.0;\n"
	"\tfor (int k = 0; k < 8; k++) {\n"
	"\t\tfloat ang = (float)k * 0.78539816;\n"
	"\t\tfloat2 dd = float2(cos(ang), sin(ang)) * texel_full;\n"
	"\t\tmaxi = max(maxi, image.SampleLevel(textureSampler, v_in.uv + dd * rho * 0.5, 0.0).g);\n"
	"\t\tmaxi = max(maxi, image.SampleLevel(textureSampler, v_in.uv + dd * rho, 0.0).g);\n"
	"\t}\n"
	"\tfloat w = smoothstep(0.25, 0.5, coh);\n"
	"\tfloat maxnb = lerp(maxi, maxn, w);\n"
	"\tfloat score = saturate((f - maxnb) / (ridge_eps * max(f, 0.001)) + 1.0);\n"
	"\tfloat c = score * ft.r;\n"
	"\treturn float4(c, c, c, c);\n"
	"}\n"
	"\n"
	"/* 13 - Elimine les fragments trop courts (points parasites) */\n"
	"float4 PSPrune(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat c0 = image.Sample(textureSampler, v_in.uv).r;\n"
	"\tif (c0 < 0.002)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat4 j = mask_tex.SampleLevel(textureSampler, v_in.uv, 0.0);\n"
	"\tfloat tr = j.x + j.y + 0.000001;\n"
	"\tfloat c2 = -(j.x - j.y) / tr;\n"
	"\tfloat s2 = -2.0 * j.z / tr;\n"
	"\tfloat th = 0.5 * atan2(s2, c2);\n"
	"\tfloat2 ld = float2(cos(th), sin(th)) * texel_full * prune_step;\n"
	"\tfloat mass = 0.0;\n"
	"\tfor (int i = -5; i <= 5; i++)\n"
	"\t\tmass += image.SampleLevel(textureSampler, v_in.uv + ld * (float)i, 0.0).r;\n"
	"\tmass = mass / 11.0;\n"
	"\tfloat keep = 1.0;\n"
	"\tif (prune_step > 0.01)\n"
	"\t\tkeep = smoothstep(0.18, 0.34, mass);\n"
	"\tfloat c = c0 * keep;\n"
	"\treturn float4(c, c, c, c);\n"
	"}\n"
	"\n"
	"/* 12b - Stabilite temporelle de la LIGNE CENTRALE (pleine res).\n"
	" * image = ligne centrale de cette image, mask_tex = ligne stabilisee de\n"
	" * l'image precedente. Moyenne temporelle forte quand le trait ne fait que\n"
	" * \"scintiller\" (deplacement <= 1 px) ; mise a jour immediate quand il bouge\n"
	" * vraiment (compare les deux versions floutees) : pas de traine. */\n"
	"float4 PSTemporal(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat cur = image.Sample(textureSampler, v_in.uv).r;\n"
	"\tfloat prev = mask_tex.Sample(textureSampler, v_in.uv).r;\n"
	"\tif (cur < 0.002 && prev < 0.002)\n"
	"\t\treturn float4(0.0, 0.0, 0.0, 0.0);\n"
	"\tfloat cb = cur;\n"
	"\tfloat pb = prev;\n"
	"\tfloat ws = 1.0;\n"
	"\tfor (int k = 0; k < 8; k++) {\n"
	"\t\tfloat ang = (float)k * 0.78539816;\n"
	"\t\tfloat2 dir = float2(cos(ang), sin(ang)) * texel_full;\n"
	"\t\tfloat2 d1 = dir * 1.4;\n"
	"\t\tfloat2 d2 = dir * 2.8;\n"
	"\t\tcb += 0.647 * image.SampleLevel(textureSampler, v_in.uv + d1, 0.0).r + 0.175 * image.SampleLevel(textureSampler, v_in.uv + d2, 0.0).r;\n"
	"\t\tpb += 0.647 * mask_tex.SampleLevel(textureSampler, v_in.uv + d1, 0.0).r + 0.175 * mask_tex.SampleLevel(textureSampler, v_in.uv + d2, 0.0).r;\n"
	"\t\tws += 0.822;\n"
	"\t}\n"
	"\tcb = cb / ws;\n"
	"\tpb = pb / ws;\n"
	"\tfloat mo = abs(cb - pb) / (cb + pb + 0.02);\n"
	"\tmo = smoothstep(tmp_k0, tmp_k1, mo);\n"
	"\tfloat rate = tmp_a + (1.0 - tmp_a) * mo;\n"
	"\tfloat m = prev + (cur - prev) * rate;\n"
	"\treturn float4(m, m, m, m);\n"
	"}\n"
	"\n"
	"/* 14 - Epaisseur reglable, bords doux, dessin sur l'image d'origine */\n"
	"float4 PSFinal(VertData v_in) : TARGET\n"
	"{\n"
	"\tfloat4 c = image.Sample(textureSampler, v_in.uv);\n"
	"\tfloat dn = mask_tex.Sample(textureSampler, v_in.uv).r / dil_p;\n"
	"\tfloat a = smoothstep(dil_r - 2.0 * soft * dil_r, dil_r + 2.0 * soft * dil_r, dn);\n"
	"\tif (debug > 0.5)\n"
	"\t\treturn float4(a, a, a, 1.0);\n"
	"\treturn float4(lerp(c.rgb, out_color.rgb, a * strength), 1.0);\n"
	"}\n"
	"\n"
	"technique Detect { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSDetect(v_in); } }\n"
	"technique Pool { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSPool(v_in); } }\n"
	"technique ActInit { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSActInit(v_in); } }\n"
	"technique ActDil { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSActDil(v_in); } }\n"
	"technique Trust { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSTrust(v_in); } }\n"
	"technique RejDil { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSRejDil(v_in); } }\n"
	"technique Grad { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSGrad(v_in); } }\n"
	"technique JBox { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSJBox(v_in); } }\n"
	"technique Bridge { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSBridge(v_in); } }\n"
	"technique Compose { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSCompose(v_in); } }\n"
	"technique Temporal { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSTemporal(v_in); } }\n"
	"technique Blur { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSBlur(v_in); } }\n"
	"technique Feat { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSFeat(v_in); } }\n"
	"technique Ridge { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSRidge(v_in); } }\n"
	"technique Prune { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSPrune(v_in); } }\n"
	"technique Final { pass { vertex_shader = VSDefault(v_in); pixel_shader = PSFinal(v_in); } }\n";

/*DERIVE_BEGIN*/
/* Reglages visibles par l'utilisateur (volontairement peu nombreux : chacun
 * regroupe plusieurs parametres internes qui vont dans le meme sens). */
struct user_settings {
	float detect;  /* 0..1  sensibilite de detection (teinte, saturation, luminosite) */
	float clean;   /* 0..1  rejet des smokes et des fragments parasites */
	float recon;   /* 0..1  reconstruction des interruptions (0 = off) */
	float smooth;  /* 0..1  lissage de la forme + continuite du trait */
	float thick;   /* px    epaisseur du trait */
	float stab;    /* 0..1  stabilite anti-clignotement (0 = off) */
	float soft, strength;
	float scale;   /* 1, 2 ou 4 : resolution d'analyse (1 = pleine, 2 = moitie, 4 = quart) */
};

/* Parametres internes (en pixels de l'image d'ANALYSE, donc deja divises par
 * `scale`). */
struct derived {
	float hue_c0, hue_c1, sat_min, lum_min, fill_lo, gap_step, bridge, align_lo, align_hi;
	float blur_step, gain, rho, ridge_eps, gate0, prune_step;
	float dil_step, dil_p, dil_r, soft, strength;
	float tmp_a60, tmp_k0, tmp_k1;
	float act_n, act_radius;
	float scale;
};

static float lerpf(float a, float b, float t) { return a + (b - a) * t; }
static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static void compute_derived(const struct user_settings *u, struct derived *d)
{
	const float deg2rad = 0.017453292519943295f;
	float s = clampf(u->scale, 1.0f, 4.0f);
	d->scale = s;

	/* detection */
	float det = clampf(u->detect, 0.0f, 1.0f);
	float tol = lerpf(12.0f, 44.0f, det);
	d->hue_c0 = cosf(tol * deg2rad);
	d->hue_c1 = cosf(tol * 0.5f * deg2rad);
	d->sat_min = lerpf(0.30f, 0.10f, det);
	d->lum_min = lerpf(0.16f, 0.04f, det);

	/* nettoyage : smokes (zones pleines) + fragments trop courts */
	float cl = clampf(u->clean, 0.0f, 1.0f);
	d->fill_lo = lerpf(0.70f, 0.40f, lerpf(0.4f, 1.0f, cl));
	float lmin = cl * 16.667f;
	d->prune_step = lmin / 5.0f / s;

	/* reconstruction des interruptions */
	float rc = clampf(u->recon, 0.0f, 1.0f);
	float gap = rc * 40.0f;
	d->gap_step = gap / 12.0f / s;
	d->bridge = gap < 0.5f ? 0.0f : 1.0f;
	d->align_lo = lerpf(0.80f, 0.40f, lerpf(0.30f, 0.94f, rc));
	d->align_hi = d->align_lo + 0.30f;

	/* lissage de la forme et continuite du trait */
	float sm = clampf(u->smooth, 0.0f, 1.0f);
	float sigma = lerpf(0.45f, 2.0f, sm);
	float sig_a = sigma / s; /* en pixels d'analyse */
	if (sig_a < 0.45f)
		sig_a = 0.45f;
	d->blur_step = sig_a / 1.6f;
	d->gain = sig_a * 2.5f > 1.0f ? sig_a * 2.5f : 1.0f;
	d->rho = 1.5f * sig_a + 1.0f + 2.0f;
	d->ridge_eps = lerpf(0.01f, 0.12f, sm);
	d->gate0 = 0.195f;

	/* epaisseur : la valeur affichee correspond a la largeur reelle mesuree */
	float th = clampf(u->thick, 1.0f, 8.0f) - 1.0f - 0.4f * (s - 1.0f); /* correction mesuree de l'elargissement du a la reduction */
	th = th / s;
	if (th < 0.3f)
		th = 0.3f;
	float sd = th * 0.35f > 0.6f ? th * 0.35f : 0.6f;
	d->dil_step = sd / 1.6f;
	d->dil_p = erff(1.0f / (2.0f * 1.41421356f * sd));
	d->dil_r = expf(-((th * 0.5f) * (th * 0.5f)) / (2.0f * sd * sd));
	d->soft = clampf(u->soft, 0.01f, 0.5f);
	d->strength = clampf(u->strength, 0.0f, 1.0f);

	/* stabilite temporelle : taux de mise a jour par image a 60 images/s ;
	 * la reactivite au mouvement suit automatiquement la stabilite */
	float st = clampf(u->stab, 0.0f, 1.0f);
	d->tmp_a60 = powf(0.10f, st);
	float react = lerpf(0.9f, 0.3f, st);
	d->tmp_k0 = lerpf(0.40f, 0.10f, react);
	d->tmp_k1 = d->tmp_k0 + 0.35f;
	if (s > 1.5f) {
		/* demi-resolution : un meme mouvement vaut moins de pixels d'analyse,
		 * on detecte donc le mouvement plus tot (moins de traine) */
		d->tmp_k0 = 0.10f;
		d->tmp_k1 = 0.35f;
	}

	/* carte d'activite : rayon (en pixels PLEINE resolution) autour des traits
	 * detectes ou les passes doivent calculer */
	float radius_a = (d->bridge > 0.0f ? gap / s : 0.0f) + 2.5f * sig_a + d->rho + 2.5f * sd + 8.0f / s + 4.0f;
	float radius = radius_a * s;
	if (radius < 24.0f)
		radius = 24.0f;
	float rq = ceilf(radius / (4.0f * s)); /* en pixels du quart de resolution d'analyse */
	int n = 1;
	while (((int)powf(3.0f, (float)n) - 1) / 2 < (int)rq && n < 4)
		n++;
	d->act_n = (float)n;
	d->act_radius = radius;
}

/* Horloge : (1) plusieurs rendus de la MEME image (apercu, sortie...) ne
 * recalculent rien ; (2) cadence exacte de mises a jour du contour par seconde
 * (accumulateur : la moyenne est egale a la valeur demandee quel que soit le
 * nombre d'images par seconde d'OBS, tant que celui-ci est superieur) ;
 * (3) taux de lissage temporel independant du nombre d'images par seconde. */
struct clock_state {
	uint64_t last_ft;
	uint64_t last_an;
	double next_due;
	int hist_valid;
	float a_eff;
};

/* Retourne 1 s'il faut (re)calculer le contour maintenant. `frame_ns` = duree
 * d'une image OBS. `force` : le cache du contour n'est pas utilisable. */
static int clock_step(struct clock_state *c, uint64_t ft, uint64_t frame_ns, int stab_on, float a60, float rate_hz,
		      int force)
{
	if (ft == c->last_ft && !force)
		return 0;
	c->last_ft = ft;
	double interval = rate_hz > 0.5f ? 1e9 / (double)rate_hz : 0.0;
	if (!force && interval > 0.0 && c->last_an != 0 && ft > c->last_an) {
		/* tolerance d'une demi-image : l'analyse a lieu a l'image la plus proche */
		double tol = (double)frame_ns * 0.5;
		if ((double)ft + tol < c->next_due)
			return 0;
	}
	float dt = 1.0f / 60.0f;
	if (c->last_an == 0 || ft < c->last_an)
		c->hist_valid = 0;
	else
		dt = (float)((double)(ft - c->last_an) * 1e-9);
	if (dt > 0.25f)
		c->hist_valid = 0;
	/* prochaine echeance : on avance d'un intervalle exact (pas de derive) */
	if (interval > 0.0) {
		if (c->last_an == 0 || force || (double)ft > c->next_due + interval)
			c->next_due = (double)ft + interval;
		else
			c->next_due += interval;
	}
	c->last_an = ft;
	/* le taux est defini a 60 images/s : on le convertit pour que la duree de
	 * lissage soit la meme quel que soit le rythme reel des analyses */
	float k = clampf(dt * 60.0f, 0.05f, 6.0f);
	c->a_eff = stab_on ? 1.0f - powf(1.0f - a60, k) : 1.0f;
	return 1;
}
/*DERIVE_END*/

struct outline_filter {
	obs_source_t *source;
	gs_effect_t *effect;
	gs_texrender_t *tr_a;                  /* masque brut, resolution d'analyse 8 bits */
	gs_texrender_t *tr_h1, *tr_h2, *tr_h3; /* demi-resolution d'analyse 16F */
	gs_texrender_t *tr_f1, *tr_f2, *tr_f3; /* resolution d'analyse R16F (1 canal) */
	gs_texrender_t *tr_ft;                 /* resolution d'analyse RG16F : crete (porte, F) */
	gs_texrender_t *tr_hist[2];            /* historique temporel (R16F) */
	gs_texrender_t *tr_q0, *tr_q1;         /* carte d'activite (quart de resolution d'analyse) */
	gs_texrender_t *tr_out;                /* contour calcule (cache, R16F) */
	int cache_valid;
	uint32_t cache_w, cache_h;
	float rate_hz;
	int hist_latest;
	uint32_t hist_w, hist_h;
	struct clock_state clk;

	gs_eparam_t *p_image, *p_mask, *p_act;
	gs_eparam_t *p_texel, *p_texel_full, *p_texel_q, *p_texel_src, *p_blur_dir;
	gs_eparam_t *p_target, *p_out;
	gs_eparam_t *p_hue_c0, *p_hue_c1, *p_sat_min, *p_lum_min, *p_fill_lo, *p_gap_step, *p_bridge;
	gs_eparam_t *p_align_lo, *p_align_hi, *p_gain, *p_rho, *p_ridge_eps, *p_gate0, *p_prune_step;
	gs_eparam_t *p_dil_p, *p_dil_r, *p_soft, *p_strength, *p_debug;
	gs_eparam_t *p_tmp_a, *p_tmp_k0, *p_tmp_k1, *p_act_step, *p_down_s;
	float act_step_cur;

	struct vec4 target_color;
	struct vec4 out_color;
	bool debug;
	struct derived d;
};

static const char *of_get_name(void *unused)
{
	(void)unused;
	return "Valorant Outline Smooth";
}

static void of_update(void *data, obs_data_t *s)
{
	struct outline_filter *f = data;
	vec4_from_rgba(&f->target_color, (uint32_t)obs_data_get_int(s, "color") | 0xFF000000u);
	vec4_from_rgba(&f->out_color, (uint32_t)obs_data_get_int(s, "out_color") | 0xFF000000u);

	struct user_settings u;
	u.detect = (float)obs_data_get_double(s, "detect");
	u.clean = (float)obs_data_get_double(s, "clean");
	u.recon = (float)obs_data_get_double(s, "recon");
	u.smooth = (float)obs_data_get_double(s, "smooth");
	u.thick = (float)obs_data_get_double(s, "thick");
	u.stab = (float)obs_data_get_double(s, "stab");
	u.soft = (float)obs_data_get_double(s, "soft");
	u.strength = (float)obs_data_get_double(s, "strength");
	u.scale = obs_data_get_int(s, "perf") >= 2 ? 2.0f : 1.0f;
	compute_derived(&u, &f->d);
	f->rate_hz = clampf((float)obs_data_get_double(s, "rate"), 0.0f, 360.0f);
	f->debug = obs_data_get_bool(s, "debug");
}

static void *of_create(obs_data_t *settings, obs_source_t *source)
{
	struct outline_filter *f = bzalloc(sizeof(*f));
	f->source = source;

	obs_enter_graphics();
	char *err = NULL;
	f->effect = gs_effect_create(EFFECT_SRC, "valorant_outline_smooth", &err);
	if (!f->effect) {
		blog(LOG_ERROR, "[outline-smooth] shader error: %s", err ? err : "?");
	} else {
#define P(n) gs_effect_get_param_by_name(f->effect, n)
		f->p_image = P("image");
		f->p_mask = P("mask_tex");
		f->p_act = P("act_tex");
		f->p_texel = P("texel");
		f->p_texel_full = P("texel_full");
		f->p_texel_q = P("texel_q");
		f->p_texel_src = P("texel_src");
		f->p_blur_dir = P("blur_dir");
		f->p_target = P("target_color");
		f->p_out = P("out_color");
		f->p_hue_c0 = P("hue_c0");
		f->p_hue_c1 = P("hue_c1");
		f->p_sat_min = P("sat_min");
		f->p_lum_min = P("lum_min");
		f->p_fill_lo = P("fill_lo");
		f->p_gap_step = P("gap_step");
		f->p_bridge = P("bridge");
		f->p_align_lo = P("align_lo");
		f->p_align_hi = P("align_hi");
		f->p_gain = P("gain");
		f->p_rho = P("rho");
		f->p_ridge_eps = P("ridge_eps");
		f->p_gate0 = P("gate0");
		f->p_prune_step = P("prune_step");
		f->p_dil_p = P("dil_p");
		f->p_dil_r = P("dil_r");
		f->p_soft = P("soft");
		f->p_strength = P("strength");
		f->p_debug = P("debug");
		f->p_tmp_a = P("tmp_a");
		f->p_tmp_k0 = P("tmp_k0");
		f->p_tmp_k1 = P("tmp_k1");
		f->p_act_step = P("act_step");
		f->p_down_s = P("down_s");
#undef P
	}
	bfree(err);
	f->tr_a = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	f->tr_h1 = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->tr_h2 = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->tr_h3 = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	/* intermediaires a la resolution d'analyse : 1 canal (R16F) = 4x moins de memoire et de bande passante */
	f->tr_f1 = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	f->tr_f2 = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	f->tr_f3 = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	f->tr_ft = gs_texrender_create(GS_RG16F, GS_ZS_NONE);
	f->tr_hist[0] = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	f->tr_hist[1] = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	f->tr_q0 = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->tr_q1 = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->tr_out = gs_texrender_create(GS_R16F, GS_ZS_NONE);
	obs_leave_graphics();

	of_update(f, settings);
	return f;
}

static void destroy_tr(gs_texrender_t *t)
{
	if (t)
		gs_texrender_destroy(t);
}

static void of_destroy(void *data)
{
	struct outline_filter *f = data;
	obs_enter_graphics();
	if (f->effect)
		gs_effect_destroy(f->effect);
	destroy_tr(f->tr_a);
	destroy_tr(f->tr_h1);
	destroy_tr(f->tr_h2);
	destroy_tr(f->tr_h3);
	destroy_tr(f->tr_f1);
	destroy_tr(f->tr_f2);
	destroy_tr(f->tr_f3);
	destroy_tr(f->tr_ft);
	destroy_tr(f->tr_hist[0]);
	destroy_tr(f->tr_hist[1]);
	destroy_tr(f->tr_q0);
	destroy_tr(f->tr_q1);
	destroy_tr(f->tr_out);
	obs_leave_graphics();
	bfree(f);
}

static void of_defaults(obs_data_t *s)
{
	/* violet (0xAABBGGRR) : R=200 G=60 B=255 */
	obs_data_set_default_int(s, "color", 0xFFFF3CC8);
	obs_data_set_default_int(s, "out_color", 0xFFFF3CC8);
	obs_data_set_default_double(s, "detect", 0.50);
	obs_data_set_default_double(s, "clean", 0.60);
	obs_data_set_default_double(s, "recon", 0.50);
	obs_data_set_default_double(s, "smooth", 0.30);
	obs_data_set_default_double(s, "thick", 4.0);
	obs_data_set_default_double(s, "stab", 0.70);
	obs_data_set_default_double(s, "soft", 0.12);
	obs_data_set_default_double(s, "strength", 1.0);
	obs_data_set_default_double(s, "rate", 60.0);
	obs_data_set_default_int(s, "perf", 1);
	obs_data_set_default_bool(s, "debug", false);
}

static obs_properties_t *of_properties(void *data)
{
	(void)data;
	obs_properties_t *p = obs_properties_create();
	obs_properties_add_color(p, "color", "Couleur du contour dans le jeu");
	obs_properties_add_float_slider(p, "detect", "1 - Détection (haut = repère plus de nuances)", 0.0, 1.0, 0.005);
	obs_properties_add_float_slider(p, "clean", "2 - Nettoyage (haut = ignore smokes et points parasites)", 0.0, 1.0,
					0.005);
	obs_properties_add_float_slider(p, "recon", "3 - Reconstruction des interruptions (0 = off)", 0.0, 1.0, 0.005);
	obs_properties_add_float_slider(p, "smooth", "4 - Lissage et continuité du trait", 0.0, 1.0, 0.005);
	obs_properties_add_float_slider(p, "thick", "5 - Épaisseur du trait (px)", 1.0, 8.0, 0.05);
	obs_properties_add_float_slider(p, "stab", "6 - Stabilité anti-clignotement (0 = off)", 0.0, 1.0, 0.005);
	obs_properties_add_float_slider(p, "soft", "7 - Douceur des bords", 0.01, 0.4, 0.005);
	obs_properties_add_float_slider(p, "strength", "8 - Opacité", 0.0, 1.0, 0.005);
	obs_properties_add_float_slider(p, "rate", "9 - Mises à jour du contour par seconde (0 = à chaque image)", 0.0,
					360.0, 1.0);
	obs_property_t *perf = obs_properties_add_list(p, "perf", "10 - Performance", OBS_COMBO_TYPE_LIST,
						       OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(perf, "Qualité (analyse pleine résolution)", 1);
	obs_property_list_add_int(perf, "Rapide (analyse à demi-résolution, environ 2x plus léger)", 2);
	obs_properties_add_color(p, "out_color", "Couleur du contour affiché");
	obs_properties_add_bool(p, "debug", "Afficher le masque (réglage)");
	return p;
}

struct dims {
	uint32_t w, h;       /* image du jeu */
	uint32_t fw, fh;     /* resolution d'analyse */
	uint32_t hw, hh;     /* moitie de la resolution d'analyse */
	uint32_t qw, qh;     /* quart de la resolution d'analyse */
	struct vec2 texel, texel_full, texel_q, texel_src, zero;
};

/* Re-applique TOUS les parametres : indispensable avant CHAQUE passe,
 * car libobs les efface a la fin de chaque technique. */
static void apply_params(struct outline_filter *f, const struct dims *dm, const struct vec2 *blur_dir)
{
	const struct derived *d = &f->d;
	gs_effect_set_vec2(f->p_texel, &dm->texel);
	gs_effect_set_vec2(f->p_texel_full, &dm->texel_full);
	gs_effect_set_vec2(f->p_texel_q, &dm->texel_q);
	gs_effect_set_vec2(f->p_texel_src, &dm->texel_src);
	gs_effect_set_vec2(f->p_blur_dir, blur_dir);
	gs_effect_set_vec4(f->p_target, &f->target_color);
	gs_effect_set_vec4(f->p_out, &f->out_color);
	gs_effect_set_float(f->p_hue_c0, d->hue_c0);
	gs_effect_set_float(f->p_hue_c1, d->hue_c1);
	gs_effect_set_float(f->p_sat_min, d->sat_min);
	gs_effect_set_float(f->p_lum_min, d->lum_min);
	gs_effect_set_float(f->p_fill_lo, d->fill_lo);
	gs_effect_set_float(f->p_gap_step, d->gap_step);
	gs_effect_set_float(f->p_bridge, d->bridge);
	gs_effect_set_float(f->p_align_lo, d->align_lo);
	gs_effect_set_float(f->p_align_hi, d->align_hi);
	gs_effect_set_float(f->p_gain, d->gain);
	gs_effect_set_float(f->p_rho, d->rho);
	gs_effect_set_float(f->p_ridge_eps, d->ridge_eps);
	gs_effect_set_float(f->p_gate0, d->gate0);
	gs_effect_set_float(f->p_prune_step, d->prune_step);
	gs_effect_set_float(f->p_dil_p, d->dil_p);
	gs_effect_set_float(f->p_dil_r, d->dil_r);
	gs_effect_set_float(f->p_soft, d->soft);
	gs_effect_set_float(f->p_strength, d->strength);
	gs_effect_set_float(f->p_debug, f->debug ? 1.0f : 0.0f);
	gs_effect_set_float(f->p_tmp_a, f->clk.a_eff);
	gs_effect_set_float(f->p_tmp_k0, d->tmp_k0);
	gs_effect_set_float(f->p_tmp_k1, d->tmp_k1);
	gs_effect_set_float(f->p_act_step, f->act_step_cur);
	gs_effect_set_float(f->p_down_s, d->scale);
}

/* Rend `tech` dans `dst` (dw x dh) en lisant `src` (et `src2`, `act` si non nuls). */
static bool draw_pass(struct outline_filter *f, gs_texrender_t *dst, uint32_t dw, uint32_t dh, gs_texture_t *src,
		      gs_texture_t *src2, gs_texture_t *act, const char *tech, const struct dims *dm,
		      const struct vec2 *blur_dir)
{
	gs_texrender_reset(dst);
	if (!gs_texrender_begin(dst, dw, dh))
		return false;
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)dw, 0.0f, (float)dh, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	apply_params(f, dm, blur_dir);
	gs_effect_set_texture(f->p_image, src);
	if (src2)
		gs_effect_set_texture(f->p_mask, src2);
	if (act)
		gs_effect_set_texture(f->p_act, act);
	while (gs_effect_loop(f->effect, tech))
		gs_draw_sprite(src, 0, dw, dh);
	gs_blend_state_pop();
	gs_texrender_end(dst);
	return true;
}

static gs_texture_t *tex_of(gs_texrender_t *t) { return gs_texrender_get_texture(t); }

/* Dessine l'image du jeu + le contour calcule (directement depuis l'image
 * d'entree du filtre : aucune copie pleine resolution). */
static bool draw_final(struct outline_filter *f, const struct dims *dm)
{
	gs_texture_t *outline = tex_of(f->tr_out);
	if (!outline)
		return false;
	f->act_step_cur = 1.0f;
	apply_params(f, dm, &dm->zero);
	gs_effect_set_texture(f->p_mask, outline);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
	obs_source_process_filter_tech_end(f->source, f->effect, dm->w, dm->h, "Final");
	gs_blend_state_pop();
	return true;
}

static void of_render(void *data, gs_effect_t *unused)
{
	(void)unused;
	struct outline_filter *f = data;

	if (!f->effect || !f->tr_a || !f->tr_h1 || !f->tr_h2 || !f->tr_h3 || !f->tr_f1 || !f->tr_f2 || !f->tr_f3 ||
	    !f->tr_ft || !f->tr_hist[0] || !f->tr_hist[1] || !f->tr_q0 || !f->tr_q1 || !f->tr_out || !f->p_tmp_a ||
	    !f->p_act || !f->p_down_s || !f->p_image || !f->p_mask) {
		obs_source_skip_video_filter(f->source);
		return;
	}

	obs_source_t *target = obs_filter_get_target(f->source);
	uint32_t w = obs_source_get_base_width(target);
	uint32_t h = obs_source_get_base_height(target);
	if (!w || !h) {
		obs_source_skip_video_filter(f->source);
		return;
	}

	struct dims dm;
	uint32_t s = (uint32_t)(f->d.scale + 0.5f);
	if (s < 1)
		s = 1;
	dm.w = w;
	dm.h = h;
	dm.fw = w / s > 0 ? w / s : 1;
	dm.fh = h / s > 0 ? h / s : 1;
	dm.hw = dm.fw / 2 > 0 ? dm.fw / 2 : 1;
	dm.hh = dm.fh / 2 > 0 ? dm.fh / 2 : 1;
	dm.qw = dm.hw / 2 > 0 ? dm.hw / 2 : 1;
	dm.qh = dm.hh / 2 > 0 ? dm.hh / 2 : 1;
	vec2_set(&dm.texel, 1.0f / (float)dm.hw, 1.0f / (float)dm.hh);
	vec2_set(&dm.texel_full, 1.0f / (float)dm.fw, 1.0f / (float)dm.fh);
	vec2_set(&dm.texel_q, 1.0f / (float)dm.qw, 1.0f / (float)dm.qh);
	vec2_set(&dm.texel_src, 1.0f / (float)w, 1.0f / (float)h);
	vec2_zero(&dm.zero);

	/* Faut-il recalculer le contour pour cette image ? (cadence demandee,
	 * rendus multiples d'une meme image...) */
	if (f->cache_w != dm.fw || f->cache_h != dm.fh)
		f->cache_valid = 0;
	bool stab_on = f->d.tmp_a60 < 0.995f;
	bool analyze = clock_step(&f->clk, obs_get_video_frame_time(), obs_get_frame_interval_ns(), stab_on,
				  f->d.tmp_a60, f->rate_hz, !f->cache_valid) != 0;
	if (f->hist_w != dm.fw || f->hist_h != dm.fh)
		f->clk.hist_valid = 0;

	if (!obs_source_process_filter_begin(f->source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
		return;

	f->act_step_cur = 1.0f;

	if (analyze) {
		struct vec2 blur_h, blur_v, dil_h, dil_v;
		vec2_set(&blur_h, f->d.blur_step / (float)dm.fw, 0.0f);
		vec2_set(&blur_v, 0.0f, f->d.blur_step / (float)dm.fh);
		vec2_set(&dil_h, f->d.dil_step / (float)dm.fw, 0.0f);
		vec2_set(&dil_v, 0.0f, f->d.dil_step / (float)dm.fh);

		/* Detection directement a la resolution d'analyse, depuis l'image du jeu */
		gs_texrender_reset(f->tr_a);
		if (!gs_texrender_begin(f->tr_a, dm.fw, dm.fh))
			goto fail;
		struct vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		gs_ortho(0.0f, (float)dm.fw, 0.0f, (float)dm.fh, -100.0f, 100.0f);
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		apply_params(f, &dm, &dm.zero);
		obs_source_process_filter_tech_end(f->source, f->effect, dm.fw, dm.fh, "Detect");
		gs_blend_state_pop();
		gs_texrender_end(f->tr_a);

		gs_texture_t *mask = tex_of(f->tr_a);
		gs_texture_t *act = NULL;
		if (!mask)
			goto fail;

		/* Demi-resolution : reduction + carte d'activite */
		if (!draw_pass(f, f->tr_h1, dm.hw, dm.hh, mask, NULL, NULL, "Pool", &dm, &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_q0, dm.qw, dm.qh, tex_of(f->tr_h1), NULL, NULL, "ActInit", &dm, &dm.zero))
			goto fail;
		{
			gs_texrender_t *src_q = f->tr_q0, *dst_q = f->tr_q1;
			int n = (int)f->d.act_n;
			float step = 1.0f;
			for (int i = 0; i < n; i++) {
				f->act_step_cur = step;
				if (!draw_pass(f, dst_q, dm.qw, dm.qh, tex_of(src_q), NULL, NULL, "ActDil", &dm, &dm.zero))
					goto fail;
				gs_texrender_t *tmp = src_q;
				src_q = dst_q;
				dst_q = tmp;
				step *= 3.0f;
			}
			f->act_step_cur = 1.0f;
			act = tex_of(src_q);
		}
		if (!act)
			goto fail;

		if (!draw_pass(f, f->tr_h2, dm.hw, dm.hh, tex_of(f->tr_h1), NULL, act, "Trust", &dm, &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_h3, dm.hw, dm.hh, tex_of(f->tr_h1), tex_of(f->tr_h2), act, "RejDil", &dm,
			       &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_h2, dm.hw, dm.hh, tex_of(f->tr_h3), NULL, NULL, "Grad", &dm, &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_h1, dm.hw, dm.hh, tex_of(f->tr_h2), NULL, NULL, "JBox", &dm, &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_h2, dm.hw, dm.hh, tex_of(f->tr_h1), tex_of(f->tr_h3), act, "Bridge", &dm,
			       &dm.zero))
			goto fail;

		/* Resolution d'analyse */
		if (!draw_pass(f, f->tr_f1, dm.fw, dm.fh, mask, tex_of(f->tr_h2), NULL, "Compose", &dm, &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_f2, dm.fw, dm.fh, tex_of(f->tr_f1), NULL, act, "Blur", &dm, &blur_h))
			goto fail;
		if (!draw_pass(f, f->tr_f3, dm.fw, dm.fh, tex_of(f->tr_f2), NULL, act, "Blur", &dm, &blur_v))
			goto fail;
		if (!draw_pass(f, f->tr_ft, dm.fw, dm.fh, tex_of(f->tr_f1), tex_of(f->tr_f3), NULL, "Feat", &dm,
			       &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_f1, dm.fw, dm.fh, tex_of(f->tr_ft), tex_of(f->tr_h1), NULL, "Ridge", &dm,
			       &dm.zero))
			goto fail;
		if (!draw_pass(f, f->tr_f3, dm.fw, dm.fh, tex_of(f->tr_f1), tex_of(f->tr_h1), NULL, "Prune", &dm,
			       &dm.zero))
			goto fail;

		/* Stabilite temporelle de la ligne centrale */
		gs_texture_t *cline = tex_of(f->tr_f3);
		if (!cline)
			goto fail;
		if (stab_on) {
			gs_texture_t *prev = f->clk.hist_valid ? tex_of(f->tr_hist[f->hist_latest]) : cline;
			int widx = f->clk.hist_valid ? 1 - f->hist_latest : 0;
			if (!prev ||
			    !draw_pass(f, f->tr_hist[widx], dm.fw, dm.fh, cline, prev, NULL, "Temporal", &dm, &dm.zero))
				goto fail;
			f->hist_latest = widx;
			f->clk.hist_valid = 1;
			f->hist_w = dm.fw;
			f->hist_h = dm.fh;
			cline = tex_of(f->tr_hist[f->hist_latest]);
			if (!cline)
				goto fail;
		} else {
			f->clk.hist_valid = 0;
		}
		if (!draw_pass(f, f->tr_f2, dm.fw, dm.fh, cline, NULL, act, "Blur", &dm, &dil_h))
			goto fail;
		if (!draw_pass(f, f->tr_out, dm.fw, dm.fh, tex_of(f->tr_f2), NULL, act, "Blur", &dm, &dil_v))
			goto fail;
		f->cache_valid = 1;
		f->cache_w = dm.fw;
		f->cache_h = dm.fh;
	}

	/* Image du jeu + dernier contour calcule */
	if (!draw_final(f, &dm))
		goto fail;
	return;

fail:
	f->cache_valid = 0;
	obs_source_skip_video_filter(f->source);
}

static struct obs_source_info outline_filter_info = {
	.id = "valorant_outline_smooth",
	.type = OBS_SOURCE_TYPE_FILTER,
	.output_flags = OBS_SOURCE_VIDEO,
	.get_name = of_get_name,
	.create = of_create,
	.destroy = of_destroy,
	.update = of_update,
	.get_defaults = of_defaults,
	.get_properties = of_properties,
	.video_render = of_render,
};

bool obs_module_load(void)
{
	obs_register_source(&outline_filter_info);
	blog(LOG_INFO, "[outline-smooth] v19 charge");
	return true;
}
