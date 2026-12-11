"""Streamlit interface for Scarlet Dish."""
from base64 import b64encode
from functools import partial
from html import escape
import os
from pathlib import Path
import re
from threading import RLock

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from assets import AssetError, resolve_assets
from adaptation_v3 import CUSTOM_CUISINE, SOURCE_PROFILES, TARGETS
from recipe_system import RecipeSystem

LOGO = Path(__file__).with_name("logo.png")
HERO = Path(__file__).with_name("scarlet-hero.webp")
EMBLEM = Path(__file__).with_name("scarlet-emblem.webp")

st.set_page_config(page_title="Scarlet Dish", page_icon=str(LOGO), layout="wide")
st.html(Path(__file__).with_name("ui.css"))
hero_uri = b64encode(HERO.read_bytes()).decode("ascii")
emblem_uri = b64encode(EMBLEM.read_bytes()).decode("ascii")
st.html(f"""
<header class="scarlet-hero">
  <img class="scarlet-hero-photo" src="data:image/webp;base64,{hero_uri}" alt="" fetchpriority="high">
  <div class="scarlet-hero-content">
    <div class="scarlet-hero-brand">
      <img src="data:image/webp;base64,{emblem_uri}" alt="" width="38" height="38">
      <p>South Asian recipe discovery</p>
    </div>
    <h1>Scarlet Dish</h1>
    <p class="scarlet-hero-description">Find recipes for your pantry, explore similar dishes, or adapt a favorite to another cuisine.</p>
  </div>
</header>
""")

PANTRY_EXAMPLE = ("cauliflower", "potato", "lentils", "carrot", "garlic")
FEATURED_DISHES = ("Dal Tadka", "Karahi", "Butter Chicken", "Samosa", "Biryani")
BROWSE, PASTE, MANUAL = "Browse dishes", "Paste a recipe", "Enter a name or ID"
SEASONS = ("Any season", "Summer", "Monsoon", "Autumn", "Late autumn", "Winter", "Spring")
PASTE_EXAMPLE = """Ratatouille
Ingredients:
1 eggplant
2 zucchini
3 tomatoes
2 tbsp olive oil
Steps:
Sauté the vegetables in olive oil.
Add tomatoes and simmer until tender."""

MODE_GUIDES = {
    "Pantry": {
        "heading": "Cook with what you have",
        "intro": "Build your pantry to see which recipes you can make and what you might need to buy.",
        "method": "Recipes rank higher when you have more of their essential ingredients. A Bangladesh season gives recipes with seasonal produce a small boost.",
        "submit": "Find pantry recipes",
        "spinner": "Matching your ingredients…",
    },
    "Similar dishes": {
        "heading": "Find similar dishes",
        "intro": "Pick a dish from the catalog or paste a recipe to find dishes with similar ingredients and cooking methods.",
        "method": "The search leaves out the source dish and its near-duplicates.",
        "submit": "Find similar dishes",
        "spinner": "Comparing dishes…",
    },
    "Adapt a dish": {
        "heading": "Adapt a dish",
        "intro": "Pick a dish or paste your own recipe, then choose a target cuisine.",
        "method": "The plan shows which seasonings or techniques to try, when to use them, and what to keep from the original dish.",
        "submit": "Create adaptation plan",
        "spinner": "Preparing your adaptation…",
    },
}
mode = st.radio("Find a recipe", ("Adapt a dish", "Pantry", "Similar dishes"), horizontal=True,
                key="scarlet_modes", label_visibility="collapsed")
guide = MODE_GUIDES[mode]


# A hot reload can replace the class while Streamlit keeps its resource cache.
@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs={type: id})
def runtime(system_type, local, repo, revision, _token):
    # Hub permissions are app-wide. Avoid putting the token in Streamlit's cache key.
    resolve = partial(resolve_assets, local, repo, revision, _token)
    return system_type(resolve=resolve), RLock()


def setting(name):
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


def get_runtime():
    return runtime(
        RecipeSystem, setting("RECIPE_SYSTEM_DIR"), setting("SCARLET_HF_REPO"),
        setting("SCARLET_HF_REVISION"), setting("HF_TOKEN"),
    )


def dish_options(mode):
    choices = {}
    if mode == "Adapt a dish":
        choices.update({
            f"{profile['title']} · Starter recipe": name
            for name, profile in SOURCE_PROFILES.items()
        })
    try:
        system, lock = get_runtime()
        with lock:
            with st.spinner("Loading available dishes…"):
                catalog = system.dish_catalog
    except AssetError as error:
        st.warning(str(error))
        return choices

    featured = {title: position for position, title in enumerate(FEATURED_DISHES)}
    ordered = sorted(catalog, key=lambda row: (featured.get(row[0], len(featured)), row[0].casefold(), row[1]))
    choices.update({f"{title} · {cuisine} · {recipe_id}": recipe_id for title, cuisine, recipe_id in ordered})
    return choices


def add_to_pantry(items):
    tags = st.session_state.get("pantry_tags", [])
    st.session_state["pantry_tags"] = list(dict.fromkeys([*tags, *items]))


def add_pasted_ingredients():
    items = re.split(r"[,;\n]", st.session_state["pantry_bulk"])
    add_to_pantry([item.strip() for item in items if item.strip()])
    st.session_state["pantry_bulk"] = ""


def pantry_input():
    try:
        system, lock = get_runtime()
        with lock:
            ingredients = system.pantry_ingredients
    except AssetError as error:
        st.warning(str(error))
        ingredients = []

    tags = st.multiselect(
        "Your ingredients", ingredients, key="pantry_tags", persist_state="session",
        accept_new_options=True, filter_mode="contains", select_all=False, wrap=True,
        placeholder="Search or add an ingredient",
        help="Choose a suggestion or select Add to keep the name you typed. English and common Bengali names work.",
    )
    with st.expander("Paste an ingredient list"):
        st.text_area(
            "Ingredient list", key="pantry_bulk", placeholder="potato, lentils, garlic", height=105,
            help="Separate ingredients with commas or put each on its own line.",
        )
        st.button("Add to pantry", on_click=add_pasted_ingredients)
    return "\n".join(tags)


def ingredient_chips(label, items, kind="match"):
    if not items:
        return ""
    chips = "".join(f'<li>{escape(item)}</li>' for item in items)
    return f"""
    <div class="recipe-facts recipe-facts-{kind}">
      <p>{label}</p>
      <ul>{chips}</ul>
    </div>
    """


def recipe_meta(row):
    return " · ".join(escape(row[field]) for field in ("cuisine", "category") if row.get(field))


def match_card(row, pantry):
    matched = row["matched_ingredients"]
    recipe_id = f'<span>Recipe ID <code>{escape(row["recipe_id"])}</code></span>'
    if pantry:
        missing = row["missing_essentials"]
        other = row["missing_other_ingredients"]
        if missing:
            status = f"{len(missing)} {'essential' if len(missing) == 1 else 'essentials'} missing"
            status_class = "missing"
            coverage = round(100 * row["core_coverage"])
        else:
            status = "All essentials on hand"
            status_class = "ready"
            coverage = 100
        overview = f"""
        <div class="recipe-coverage">
          <meter min="0" max="100" value="{coverage}" aria-label="Essentials on hand, {coverage}%"></meter>
          <span>{coverage}% of essentials</span>
        </div>
        {ingredient_chips("On hand", matched)}
        {ingredient_chips("Missing essentials", missing, "missing")}
        """
        details_label = f"{len(other)} other {'ingredient' if len(other) == 1 else 'ingredients'} to add" if other else "Recipe details"
        details = ingredient_chips("Other ingredients to add", other, "other")
        details += ingredient_chips("In season in Bangladesh", row["in_season_ingredients"], "seasonal")
        details += f'<p class="recipe-footnote">{recipe_id}</p>'
    else:
        status = f"{len(matched)} shared {'ingredient' if len(matched) == 1 else 'ingredients'}"
        status_class = "similar"
        overview = ingredient_chips("Shared ingredients", matched)
        details_label = "Recipe details"
        details = f'<p class="recipe-footnote">{recipe_id}<span>Similarity score <code>{row["score"]:.2f}</code></span></p>'

    return f"""
    <article class="recipe-card recipe-card-{status_class}">
      <div class="recipe-card-top">
        <p class="recipe-meta">{recipe_meta(row)}</p>
        <span class="recipe-status">{status}</span>
      </div>
      <h3>{escape(row["title"])}</h3>
      <div class="recipe-overview">{overview}</div>
      <details class="recipe-details">
        <summary>{details_label}</summary>
        <div class="recipe-details-body">{details}</div>
      </details>
    </article>
    """


def listing(results, *, pantry=False):
    if results:
        cards = "".join(match_card(row, pantry) for row in results)
        st.html(f'<div class="recipe-grid">{cards}</div>')


def result_heading(title, detail):
    st.html(f"""
    <header class="results-heading">
      <h2>{title}</h2>
      <p>{escape(detail)}</p>
    </header>
    """)


def show_adaptation(result):
    if result["status"] != "ok":
        st.info(result["message"])
        return
    source = result["source"]
    source_cuisine = source.get("cuisine")
    cuisine = escape(result["target_cuisine"])
    route = f'{escape(source_cuisine)} <span aria-hidden="true">→</span> {cuisine}' if source_cuisine else cuisine
    recipe_id = f' <span class="adapt-id">· {escape(source["recipe_id"])}</span>' if source.get("recipe_id") else ""
    st.html(f"""
    <header class="adapt-hero">
      <p class="adapt-route">{route}{recipe_id}</p>
      <h2>{escape(result["title"])}</h2>
      <p>Use the original recipe’s quantities as your starting point.</p>
    </header>
    """)
    if result["catalog_note"]:
        st.warning(result["catalog_note"])

    changes = "".join(
        f'<div class="adapt-change"><p>{escape(change["instruction"])}</p>'
        f'<p class="adapt-reason">{escape(change["reason"])}</p></div>'
        for change in result["changes"]
    )
    keep = ""
    if result["identity_preserved"]:
        items = "".join(f'<li>{escape(detail)}</li>' for detail in result["identity_preserved"])
        keep = f'<section class="adapt-panel adapt-keep"><h3>Keep from the original</h3><ul>{items}</ul></section>'
    st.html(f"""
    <div class="adapt-plan">
      <section class="adapt-panel adapt-flavor"><h3>The flavor plan</h3>{changes}</section>
      {keep}
    </div>
    """)

    ingredients_tab, method_tab = st.tabs((f'Ingredients ({len(result["ingredients"])})', f'Method ({len(result["steps"])})'))
    with ingredients_tab:
        ingredients = []
        for item in result["ingredients"]:
            optional = item["kind"] == "optional_addition"
            note = '<span class="adapt-optional">Optional addition</span>' if optional else ""
            ingredients.append(f'<li><span>{escape(item["name"])}</span>{note}</li>')
        st.html('<ul class="adapt-ingredients">' + "".join(ingredients) + '</ul>')
    with method_tab:
        steps = []
        for step in result["steps"]:
            is_adaptation = step["kind"] == "adaptation"
            css = ' class="adapt-method-change"' if is_adaptation else ""
            note = '<strong>Adaptation step</strong>' if is_adaptation else ""
            steps.append(f'<li{css}><div>{note}<p>{escape(step["instruction"])}</p></div></li>')
        st.html('<ol class="adapt-method">' + "".join(steps) + '</ol>')
    if result["references"]:
        with st.expander("References"):
            for reference in result["references"]:
                st.link_button(reference["title"], reference["url"])

input_column, guide_column = st.columns((2.25, 1), gap="medium")
mode_key = {"Pantry": "pantry", "Similar dishes": "similar", "Adapt a dish": "adapt"}[mode]
source = None
with input_column, st.container(key="scarlet_inputs"):
    st.header(guide["heading"], anchor=False)
    st.html(f'<p class="scarlet-intro">{guide["intro"]}</p>')
    if mode == "Pantry":
        query = pantry_input()
    else:
        source = st.radio(
            "Recipe source", (BROWSE, PASTE, MANUAL), horizontal=True,
            key=f"{mode_key}_source", persist_state="session",
        )
        if source == BROWSE:
            choices = dish_options(mode)
            dish = st.selectbox(
                "Available dishes", tuple(choices), index=None,
                key=f"{mode_key}_dish", persist_state="session",
                filter_mode="contains", placeholder="Search by dish, cuisine, or recipe ID",
                help="Open the menu to browse or type to filter. To use a different recipe ID, choose Enter a name or ID.",
            )
            query = choices.get(dish, dish or "").strip()
        if mode == "Adapt a dish":
            target = st.selectbox(
                "Target cuisine", (*TARGETS, CUSTOM_CUISINE), accept_new_options=True,
                key="adapt_target", persist_state="session",
                help="Choose Custom cuisine to provide your own ingredients or techniques.",
            )

    with st.form(f"{mode_key}_search", border=False):
        if mode == "Pantry":
            season_column, count_column = st.columns(2)
            season = season_column.selectbox(
                "Bangladesh season", SEASONS, key="pantry_season",
                help="Choose Any season to rank without a seasonal boost.",
            )
            top_k = count_column.slider("Results", 1, 10, 5, key="pantry_count")
            essentials_only = st.checkbox(
                "Only show recipes with all essentials on hand", key="pantry_essentials",
                help="Some of these recipes may still need other ingredients.",
            )
            request = dict(
                ingredients=query, season=None if season == "Any season" else season,
                top_k=top_k, essentials_only=essentials_only,
            )
        else:
            if source == PASTE:
                query = st.text_area(
                    "Your recipe", placeholder=PASTE_EXAMPLE, height=225,
                    key=f"{mode_key}_recipe", persist_state="session",
                ).strip()
            elif source == MANUAL:
                query = st.text_input(
                    "Dish name or recipe ID", placeholder="Dal Tadka or RCP00001",
                    key=f"{mode_key}_manual", persist_state="session",
                ).strip()
            if mode == "Similar dishes":
                top_k = st.slider("Results", 1, 10, 5, key="similar_count")
                request = dict(query=query, top_k=top_k)
            else:
                request = dict(dish_name=query, target_cuisine=target)
                if target == CUSTOM_CUISINE:
                    st.caption("Name the cuisine and add at least one ingredient or technique.")
                    request.update(
                        custom_name=st.text_input("Custom cuisine name", placeholder="Levantine", max_chars=80, key="adapt_custom_name"),
                        custom_ingredients=st.text_area(
                            "Characteristic ingredients", placeholder="Sumac, parsley, lemon", max_chars=500, key="adapt_custom_ingredients",
                        ),
                        custom_techniques=st.text_area(
                            "Characteristic techniques", placeholder="Char a vegetable garnish", max_chars=500, key="adapt_custom_techniques",
                        ),
                    )
        submitted = st.form_submit_button(guide["submit"], type="primary")

with guide_column, st.container(key="scarlet_guide"):
    st.header("How to use it", anchor=False)
    if mode == "Pantry":
        st.markdown("Start with what you want to use up, then add the staples you already have.")
        st.caption(guide["method"])
        st.caption("Cauliflower, potato, lentils, carrot, garlic")
        st.button("Add example ingredients", on_click=add_to_pantry, args=(PANTRY_EXAMPLE,))
    elif source == PASTE:
        st.markdown("Give your recipe a title, then list the **Ingredients** and **Steps** on separate lines.")
        st.code(PASTE_EXAMPLE, language=None)
    elif source == MANUAL:
        st.markdown("Enter a dish name or the exact recipe ID for a specific version. You can find recipe IDs in **Browse dishes**.")
        st.caption(guide["method"])
    else:
        if mode == "Adapt a dish":
            st.markdown("Try **Shakshuka** with **Japanese** as the target cuisine. You can browse catalog dishes and starter recipes.")
        else:
            st.markdown("Try **Dal Tadka**. The menu shows each dish’s cuisine and recipe ID so you can identify your starting point.")
        st.caption(guide["method"])

result_key = f"{mode_key}_result"
cached_request, result = st.session_state.get(result_key, (None, None))
if submitted or (cached_request == request and result is not None):
    with st.container(key="scarlet_results"):
        if submitted:
            st.session_state.pop(result_key, None)
            result = None
            if not query:
                prompt = {
                    "Pantry": "Add at least one ingredient.",
                    BROWSE: "Choose an available dish.",
                    PASTE: "Paste a recipe to continue.",
                    MANUAL: "Enter a dish name or recipe ID.",
                }
                st.info(prompt["Pantry" if mode == "Pantry" else source])
            else:
                try:
                    with st.spinner(guide["spinner"]):
                        system, lock = get_runtime()
                        with lock:
                            if mode == "Pantry":
                                result = system.recommend_from_pantry(**request)
                            elif mode == "Similar dishes":
                                result = system.find_similar_recipes(**request)
                            else:
                                result = system.adapt_recipe(**request)
                    st.session_state[result_key] = (request, result)
                except LookupError:
                    st.info("No matching dish. Choose a suggestion from Available dishes or paste the recipe.")
                except AssetError as error:
                    st.error(str(error))
                except ValueError as error:
                    st.info(str(error))
                except (ImportError, OSError, RuntimeError) as error:
                    st.error(f"Inference failed ({type(error).__name__}). Check the installed requirements and V3 assets.")

        if result is not None:
            if mode == "Pantry":
                recipes = result["results"]
                ready = sum(not row["missing_essentials"] for row in recipes)
                summary = f"{len(recipes)} {'recipe' if len(recipes) == 1 else 'recipes'} · {ready} with all essentials"
                if result["season"]:
                    summary += f" · {result['season'].capitalize()}"
                result_heading("Pantry matches", summary)
                if result["unresolved_ingredients"]:
                    st.caption("Ingredients skipped · " + ", ".join(result["unresolved_ingredients"]))
                if not result["results"]:
                    if essentials_only:
                        st.info("No matches with all essentials on hand. Turn off the filter to see recipes with some ingredients missing.")
                    else:
                        st.info("No pantry matches. Try adding more ingredients or choosing a suggestion.")
                listing(result["results"], pantry=True)
            elif mode == "Similar dishes":
                if result["status"] == "ambiguous":
                    st.info("Several dishes match that name. Use Enter a name or ID with one of these recipe IDs.")
                    for choice in result["choices"]:
                        st.text(f"{choice['title']} · {choice['cuisine']} · {choice['recipe_id']}")
                else:
                    compared = result["source"]["title"] if result["source"] else "your recipe"
                    count = len(result["results"])
                    result_heading("Similar dishes found", f"{count} {'match' if count == 1 else 'matches'} · Compared with {compared}")
                    if not result["results"]:
                        st.info("No similar dishes found. Try another dish or a recipe with more detail.")
                    listing(result["results"])
            else:
                show_adaptation(result)
